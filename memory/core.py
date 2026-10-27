"""ЯДРО среды мысли — граф событий, свёрнутый в поле с синапсами (Игорь 10-22: «как ядро goldlab — событие и отношения, всё
прочее выведено»). Обоснования — `docs/wave-operations.ru.md`; состояние, записи органов и чтения — `memory/field.py`.

СОБЫТИЕ — начало входа мира (взгляд, звучание слова, вид места, ключ целого). СБОРКА — строка поля: слово, имя, вещь, место,
целое; её сумма — впитанное ею. Вид — всегда новое событие, сборка-ребёнок; его тождество — что он достроит сам из покоя
(L3), а время его держания делит присутствие поля (L2): каждая, кого он объясняет, впитывает вид долей времени, которое
держала его (L9) — слияний нет, однократное — малая доля, повторённое копится; ребёнок, которого не захватил другой вход,
падает — неузнанный вид вещи эпизодом, из повтора эпизодов вещь рождает ночь (L12). ВЕЩЬ — СЕМЬЯ
СЛЕДОВ: следы, что держали одни виды вместе, связывает со-возбуждение K (L9, L11) — встреча за встречей оно перерастает их
перекрытие, и семья становится одним бассейном (сборки Хебба — Litwin-Kumar & Doiron 2014; прототип из примеров — Fontanari
1990); родня вместе не держится и остаётся отдельной ямкой.
ДВА ОТНОШЕНИЯ:
    раньше       E_ij — сборка i была контекстом, когда пришла j: порядок — направлением, смежность — силой (Kahana 1996;
                 Howard & Kahana 2002); интервала синапс не несёт — проведение короче зерна (Swadlow 1985)
    объясняет    link — ведущая тождества вида из покоя (L3), долей e: 1 — припомнилась, иначе знакомость (сирот нет);
                 C_fj — j часть целого f

L1 волна      z = ∠(R̃·ê) — фаза осциллятора есть угол суперпозиции входа, пришедшего   R̃ ~ CN(0, 1) по сиду среды
              по случайным весам с задержками: сходство кодов переходит в сходство фаз без насыщения (⊗ exp(iπ(1 + tanh(R·ê)))
              до 10-26 — насыщение сводило крайние входы в одну фазу и сжимало сходство своего: на кодах вещей записи d′ 1.63
              → 0.95 при n 256 и 1.04 при n 1024, суперпозиция — 1.52 при обоих; разводить похожее — органу чувства до
              проекции, не полю)
L2 присутствие b = Re⟨Z − ā, H⟩/n;  u ← u + ¼(b − f + K̂·a − G·a − u) ×12, мембрана несётся сквозь время;
              a = [u > λ]·min(u, 1)  (LCA; G — перекрытия; новорождённая, не захваченная, не тормозит): связь в присутствии —
              выученное со-возбуждение минус перекрытие; K̂_ij = g_i·m_ij/(1 + Σ_j m_ij) по своей области, m — вода лестницы
              K (L11): весь приём сборки не выше 1 − 2·шанс — экстремум откликов её популяции на ЕЁ код (медиана ⊕ √(2 ln N)
              разбросов, как в L3; достраивание одной требует b ≥ (1 − Σ K̂)/2 — сила не достраивает того, что не выше
              приманок: похожий дом отвечает выше случайного), диагональ — её самосвязь (рождение даёт ≈ 0, держание — быстрый след,
              повтор и сон — бассейн); СИЛА — ПРИОР «ГДЕ БЫВАЛА»: g_i = cos(m_i, t) — вода i с клетками места против следа
              клеток сейчас (временной контекст — Howard & Kahana 2002: клетки мостят улицу, их коды — новизна, «здесь»
              несёт след); следа места нет — 1: в своём месте вещь достраивается своей силой, похожая в чужом — лишь
              совпадением; соседей по месту ничто не возбуждает (вещь × контекст — Diana, Yonelinas & Ranganath 2007); новорождённый ребёнок вида и известные держат вид вместе — альтернатива перепроверяется, не
              гасится (⊗ быстрая адаптация держащей за зерно: чередования не дала, лишь вдвое срезала присутствие)
L3 тождество  подсказка из покоя (точный код слова, ключ целого, всплывшее, вид) до неподвижной точки — ведущая j* = argmax u;
              знакомость e = (b_j* − m)/(b_сам(j*) − m), m — медиана откликов популяции на подсказку (обычный отклик: против
              прожитого, как код периринальной; ⊗ b_j*/b_сам до 10-26 — при верной L1 обычное сходство мира шло в долю, и имя
              похожего дома текло по знакомости;
              ⊗ сверх экстремума — знакомость тогда не градуирована: своё на записи 18…24 м из 52…73);
              припомнилась — отклик выше экстремума приманок: m ⊕ √(2 ln N) разбросов тех же откликов (σ = 1.4826·MAD), не
              ниже предела случайных кодов √(2 ln N)/√(2n) (Gumbel 1958; Hampel 1974); N — число НЕЗАВИСИМЫХ приманок,
              (tr C)²/‖C‖² кодов популяции (коды мира не случайны: у слов ~16 из 178 — по числу строк экстремум перерастал и
              точный код, 1.02 при b 0.98; меньше двух независимых — популяция есть сама вещь, приманок нет: предел шума), — и
              a_j* > ½ (Yonelinas 2002: знакомость — градуированно, припоминание — бассейн достроился), и КОНТЕКСТ ведущей
              совпал, c_j* > ½ (вещь × контекст — Diana, Yonelinas & Ranganath 2007: c — то же сходство её воды с клетками
              места со следом клеток сейчас, что и у силы; доля e — множителем c: похожее в чужом месте — лишь «похоже»;
              у слова, у самого места и без следа места c = 1). Вид звучит своей
              впитанной суммой, без самого ребёнка: держимое прежде не узнаёт; выжившие выше шанса — кого вид объясняет
L4 подача     J = gate·(Pᵀ out⁻ + J0·(a − o⁺/x_min)⁺) — всякий синапс отдаёт через зерно (out⁻ — присутствие до зерна);
              out = x·ω(1 − κ)/Δ;  gate = (1 − x)(1 − r)·h·ω·(1 + Vᵀ(xω))/(1 + давление сна)
              тело (a полов) тянет к СВОЕМУ уровню a·x_min — ошибка в своих единицах (Rao & Ballard 1999): долгая нагрузка
              предсказана тем, что поле уже держит, удар √n — к резонансу 1
              P = строки (W∘W/Σ_вход W), W = E + A + Vᵀ, V = [C > 0];  ω = 1 − усталость целых;  h = f̄/(f̄ + f)
              ЦЕЛОЕ — МОДУЛЯТОР, НЕ ДРАЙВЕР (Sherman & Guillery 1998; сильных петель нет — Crick & Koch 1998): части подают
              целому (Vᵀ), целое частям не подаёт — открывает их приём своим выходом, 1 + x·ω их целых (усталое целое
              открывает слабее; ⊗ 10-27 присутствием x — усиление прятало усталость целого, одна фраза в свежем доме не
              отступала); усиление параметрическое, нуля не раскачивает: петля «целое ↔ части» сама себя не держит (⊗ подача
              V до 10-27 — целые держались до 7.5 с, поле занято сигналом, тела не слышно)
L5 поле       H′ = κH + g·Zᵀ(J∘d·Δ) + ξ√((1 − s)(1 − κ²)),  |H′|²/n = 1,  s = Σ(J∘d)²/(Σ(J∘d)² + J0²);  вход мира —
              резонанс 1; d — сборка без частей: волну пишут части, целое её читает (его волна — сумма волн частей)
L6 ресурс     r ← r + U·x(1 − r)·Δ/миг − r·Δ/τ_rec (депрессия);  f ← f·K^(Δ/миг) + (1 − K)·min(1, x + Cx)·Δ/миг (усталость)
L7 следы      контекст c и членство m: событие ставит 1, тают окном своего этажа и этажа над ним, звучащее целое закрывает
L8 рост       событие α = (1 − предсказание)·сила звука:  E₁ += c ⊗ α;  A₁ += звезда целого по m — в первый сосуд
L9 сумма      S_j += x_j·z·Δ/τ,  wt_j += x_j·Δ/τ — вид, что вход предъявляет сейчас, впитывает КАЖДАЯ, кого он объясняет
              (L3; инстар — Grossberg 1976; Földiák 1991), ребёнок вида — так же;  Z = ∠S на конце входа; узнанное
              обновляет свою вещь; неузнанный вид ВЕЩИ строения днём не рождает — его ребёнок падает эпизодом, и вещь
              рождает ночь (L12); у речи впитавшая чужое захвачена, если оно не припомнилось (метка и захват по новизне —
              Frey & Morris 1997; Lisman & Grace 2005);  со-возбуждение: K₁ += (x∘e)(x∘e)ᵀ·Δ/миг —
              миг полного совместного держания — одна запись (фасилитация насыщается за сотни мс — Mongillo, Barak &
              Tsodyks 2008; глубина — медленная лестница), e — кого вид объясняет (Хебб: держали одно вместе; соседи по
              месту вида не объясняют — их не связывает); и с контекстом: K₁ += ((x∘e)(t∘p)ᵀ + (t∘p)(x∘e)ᵀ)·Δ/миг, t∘p —
              след клеток места в тот же миг; своей самосвязи контекст не пишет
L10 зажигание порог пересечён не входом мира: подача ≥ 2σ — продолжает (через зажигания ≥ ½) или ведомо; иначе искра
L11 синапс    ЛЕСТНИЦА СООБЩАЮЩИХСЯ СОСУДОВ (Benna & Fusi 2016): C_k du_k/dt = g_{k−1}(u_{k−1} − u_k) − g_k(u_k − u_{k+1}),
              u_{K+1} = 0;  C_k = 2^k,  g_k = 4^(−k)/τ₁ — ступень ×8 медленнее, забывание степенное (Wixted & Ebbesen 1991);
              видимый вес — первый сосуд; однократное стекает и выцветает, повторённое копится в глубине; сон — те же
              часы для синапсов, и со-удержание, где воды меньше одной записи (ни разу не подкреплено), уходит; со-возбуждение
              K живёт на той же лестнице и сном не режется: первый сосуд — быстрый след на минуты, повторённое уходит в
              глубину
L12 ночь      ДВЕ СИСТЕМЫ ПАМЯТИ (McClelland, McNaughton & O'Reilly 1995): днём кора лишь узнаёт и обновляет узнанное, бар
              узнавания стоит; неузнанный вид вещи — ЭПИЗОД гиппокампа (его волна ⊕ клетка места, где тело его держало);
              каждую ночь эпизоды проигрываются коре по местам — эпизоды одной клетки подряд — эпизод за миг (реплей —
              Wilson & McNaughton 1994; темп дня: окна следа — законы в секундах), тем же законом входа; эпизод, не
              узнанный строением коры, захватывает ЛАБИЛЬНЫЙ
              след, что его объяснил (впитал выше приманок): вещь рождается из повтора — того же дня или прежних ночей,
              однократное уходит; узнанное корой впитано; эпизод ждёт повтора, пока не станет корой, не дольше
              однократной записи в последней ступени лестницы (`memory.hippocampus`); строение растёт со скоростью сна (две
              шкалы времени — Borkar 1997)

ВЗЯТО РУКАМИ (как HAND у goldlab — всё прочее выведено): τ = 1.5 с (фасилитация — Mongillo 2008) · зерно Δ = 30 мс (ухо) ·
миг 0.2 с (дом; им же — запись со-возбуждения: миг полного совместного держания — одна запись) ·
τ_rec = 0.8 с, U = ½ (депрессия — Tsodyks & Markram 1997) · мембрана 10 мс · n = 256 осцилляторов · λ = 2σ = 2/√(2n) (бар
дома) · бассейн ½ · усталость K = 0.99 за миг 0.2 с (`FATIGUE_KEEP`, общий закон с телом) · лестница синапса: пять
ступеней, первая — минута (посттетаническая потенциация — Zucker & Regehr 2002), ёмкость ×2 и проводимость ×¼ на ступень
(Benna & Fusi 2016) · ночной проигрыш — эпизод за миг.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, TWO_PI, TWO_SIGMA, stein

TAU_S = 1.5
GRAIN_S = 0.03
TAU_REC_S = 0.8
_M_STEPS = int(round(GRAIN_S / (0.25 * 0.01)))           # мембрана 10 мс, шаг Эйлера — четверть мембраны
LADDER = 5                                                # ступеней сосудов синапса: 1 мин, 8 мин, ~1 ч, ~8.5 ч, ~3 сут
TAU_PTP_S = 60.0                                          # первая ступень — посттетаническая потенциация (Zucker & Regehr 2002)
AGE_GRAINS = int(round(MOMENT_S / GRAIN_S))                # синапсы стареют на сетке зёрен мира — мигами (ступень ≫ мига)
_R: dict = {}

_AREAS = ("слово:", "имя:", "вещь:", "chunk:", "тело:", "место:")
WORD, NAME, THING, CHUNK, BODY, PLACE, OTHER = range(7)


def grain_of(t: float) -> int:
    """Час мира `t` → зерно, в котором он лежит."""
    return int(np.floor(float(t) / GRAIN_S + 1e-6))


def _independent(Zc) -> float:
    """Сколько независимых кодов в строках `Zc` (центрированные волны популяции): (tr C)²/‖C‖²_F, C — их перекрытия
    (участие — participation ratio), через матрицу n×n."""
    torch, _dev = torch_device()
    M = Zc.conj().T @ Zc
    tr = torch.diagonal(M).real.sum()
    return float(tr * tr / (M.abs().pow(2).sum()).clamp_min(1e-30))


def _row_median(S):
    """Медиана каждой строки без nan (нижняя из двух средних) сортировкой — детерминированно; строка вся nan — nan."""
    torch, _dev = torch_device()
    n = (~torch.isnan(S)).sum(dim=1)
    med = torch.sort(S, dim=1).values.gather(1, ((n - 1).clamp(min=0) // 2)[:, None])[:, 0]   # nan сортировка кладёт в конец
    return torch.where(n > 0, med, torch.full_like(med, float("nan")))


class Core:
    """Законы среды; состояние, записи и чтения — `memory/field.BeliefCore`."""

    # ── L1 волна ──
    def _z(self, phases):
        torch, dev = torch_device()
        return torch.as_tensor(np.exp(1j * (np.asarray(phases, dtype=float)[: self.n] % TWO_PI)), dtype=torch.complex64,
                               device=dev)

    def prepare(self, size: int):
        """Проекция входа ширины `size` по сиду среды — комплексный вес (сила ⊕ задержка) каждого входа к каждому
        осциллятору (строить дорого — вне замка ядра)."""
        key = (self.n, self._seed, int(size))
        if key not in _R:
            rng = np.random.default_rng(self._seed + 1)
            shape = (self.n, int(size))
            R = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
            torch, dev = torch_device()
            _R[key] = torch.as_tensor(R, device=dev) if dev.type == "cuda" else R
        return _R[key]

    def project(self, e) -> np.ndarray:
        """Вход → n фаз: фаза осциллятора — угол суперпозиции входа по случайным комплексным весам (случайная проекция в
        популяцию — Dasgupta, Stevens & Navlakha 2017; L1)."""
        e = e.reshape(1, -1) if hasattr(e, "numel") else np.asarray(e, dtype=np.float32).reshape(1, -1)
        return self.project_rows(e)[0].cpu().numpy().astype(float)

    def project_rows(self, E):
        """Входы строками (k, D) → фазы (k, n) в [0, 2π)."""
        torch, _dev = torch_device()
        E = torch.as_tensor(E).float()
        E = E / torch.linalg.vector_norm(E, dim=1, keepdim=True).clamp_min(1e-9)
        R = self.prepare(E.shape[1])
        R = torch.as_tensor(R, device=E.device) if isinstance(R, np.ndarray) else R
        return torch.remainder(torch.angle(E.to(R.device).to(R.dtype) @ R.T), TWO_PI)

    def _cue(self, cue):
        """Подсказка (волна или фазы) мощностью одной полной сборки, |c|²/n = 1."""
        torch, dev = torch_device()
        if hasattr(cue, "numel"):
            c = cue.to(dev) if cue.is_complex() else torch.exp(1j * cue.to(dev).double())
        else:
            c = np.asarray(cue)
            c = torch.as_tensor(c, device=dev) if np.iscomplexobj(c) else self._z(c)
        c = c.to(torch.complex64)
        return c * (float(np.sqrt(self.n)) / torch.linalg.vector_norm(c).clamp_min(1e-12))

    # ── L2 объяснение ──
    def _axes(self):
        """Общая ось кодов своей популяции (область ⊕ этаж), сжатая к нулю на шум выборки (James & Stein 1961)."""
        if self._ax is None:
            torch, _dev = torch_device()
            _u, inv = torch.unique(torch.stack([self.area, self.lvl.round().long()], 1), dim=0, return_inverse=True)
            live = self.live.to(self.x.dtype)
            N = torch.zeros(int(inv.max()) + 1, dtype=live.dtype, device=live.device).index_add_(0, inv, live).clamp_min(1.0)
            m = torch.zeros((N.shape[0], self.n), dtype=self.Z.dtype, device=live.device).index_add_(
                0, inv, self.Z * live[:, None].to(self.Z.dtype)) / N[:, None]
            self._ax = (m * stein(self.n / N, m.abs().pow(2).sum(1).clamp_min(1e-12))[:, None])[inv] * live[:, None]
        return self._ax

    def _lca(self, b, G, lam, u, K, tag):
        """LCA (Rozell et al. 2008): мембрана тянется к отклику ⊕ выученному со-возбуждению своей семьи (`K`, диагональ —
        самосвязь) за вычетом торможения выживших по их перекрытию (Дейл); новорождённая, ещё не захваченная сборка (`tag`)
        не тормозит — у лабильного следа своих связей торможения ещё нет (Vogels et al. 2011)."""
        torch, _dev = torch_device()
        a = torch.where(u > lam, u.clamp(max=1.0), torch.zeros_like(u))
        for _ in range(_M_STEPS):
            u = u + 0.25 * ((b + K @ a - G @ (a * (1.0 - tag))) - u)
            a = torch.where(u > lam, u.clamp(max=1.0), torch.zeros_like(u))
        return u, a

    def _settle(self, rows, c):
        """Подсказка `c` звучит популяции `rows` из покоя (точный код, ключ, всплывшее, вид) до неподвижной точки аттрактора —
        не дольше окна поля τ (дольше подсказка не держится). → (выжившие, отклик, мембрана, присутствие)."""
        torch, _dev = torch_device()
        Zc = self.Z[rows] - self._axes()[rows]
        b = (Zc.conj() @ c).real / self.n
        lam = max(TWO_SIGMA / float(np.sqrt(2.0 * self.n)), self.x_min)
        on = b > lam
        rows, Zc, b = rows[on], Zc[on], b[on]
        if rows.numel() == 0:
            return rows, b, b, b
        G = ((Zc.conj() @ Zc.T).real / self.n).clamp(min=0.0)
        G.fill_diagonal_(0.0)
        bh, Gh = b.double().cpu().numpy(), G.double().cpu().numpy()      # малое выжившее — на хосте: шаг без синхронизации
        Kh, th = self.Kg[rows][:, rows].double().cpu().numpy(), self.tag[rows].double().cpu().numpy()
        u, a = np.zeros_like(bh), np.zeros_like(bh)
        for _ in range(int(round(TAU_S / GRAIN_S)) * _M_STEPS):
            u = u + 0.25 * ((bh + Kh @ a - Gh @ (a * (1.0 - th))) - u)
            a1 = np.where(u > lam, np.minimum(u, 1.0), 0.0)
            if np.abs(a1 - a).max() < self.x_min * GRAIN_S * 0.25:
                a = a1
                break
            a = a1
        return rows, b, torch.as_tensor(u, dtype=b.dtype, device=b.device), torch.as_tensor(a, dtype=b.dtype, device=b.device)

    def _presence(self, H):
        """ПРИСУТСТВИЕ (L2) — разреженное объяснение волны поля сборками своего этажа: мембрана несётся сквозь время, держащая
        устаёт (f), семья возбуждает своих (K̂, сила — в своём контексте). Вход вида держит в поле свою волну — ребёнок и
        известные соперничают за неё во времени."""
        torch, _dev = torch_device()
        geo = self._geo
        lam = torch.clamp(TWO_SIGMA * H.abs().pow(2).sum().sqrt() / (self.n * float(np.sqrt(2.0))), min=self.x_min)
        u, a = self._lca((geo.Zc.conj() @ H).real / self.n - self.f, geo.G, lam, self.u, self.Kg, self.tag)
        self.u.copy_(u * geo.live)
        return a * geo.live

    # ── L3 тождество ──
    def _identify(self, pop, cue) -> tuple:
        """L3 над популяцией `pop` (строки): ведущая — по мембране — объясняет подсказку всегда («примерно знаю, что это»)
        ЗНАКОМОСТЬЮ e — долей отклика самой сборки сверх обычного отклика популяции (периринальная); ПРИПОМНИЛАСЬ — её
        отклик выше экстремума приманок (`_lures`) и её аттрактор (с семьёй) достроился, a > ½; доля такой — 1. → (выжившие
        выше шанса, ведущая | None, доля, припомнилась ли)."""
        c = self._cue(cue)
        rows, b, u, a = self._settle(pop, c)
        if rows.numel() == 0:
            return rows, None, 0.0, False
        j = int(u.argmax())
        r = int(rows[j])
        mine = float(((self.Z[r] - self._axes()[r]).conj() @ self.Z[r]).real) / self.n
        usual, chance = self._lures(pop, c)
        ctx = 1.0 if int(self.area[r]) == PLACE else float(self._context(rows[j:j + 1])[0])   # место — сам контекст
        e = ctx * min(1.0, max(0.0, (float(b[j]) - usual) / max(mine - usual, 1e-12)))
        same = float(b[j]) > chance and float(a[j]) > HALF_SATURATED and ctx > HALF_SATURATED
        return rows[(a > 0.0) & (b > chance)], r, (1.0 if same else e), same

    def _lures(self, pop, c) -> tuple:
        """ОТКЛИКИ ПРИМАНОК (L3): N откликов популяции `pop` на подсказку `c` — их медиана (обычный отклик: от неё мерится
        знакомость) и экстремум (Gumbel 1958: медиана ⊕ √(2 ln N) разбросов; разброс тот, что популяция даёт на самом деле,
        σ = 1.4826·MAD нормального — Hampel 1974; не ниже предела случайных кодов 1/√(2n)): у мира коды не случайны, и
        отклик похожего — ещё не узнавание; приманок столько, сколько НЕЗАВИСИМЫХ кодов в популяции (`_independent`). →
        (медиана, экстремум)."""
        bound = TWO_SIGMA / float(np.sqrt(2.0 * self.n))
        if int(pop.numel()) < 3:
            return 0.0, bound
        Zc = self.Z[pop] - self._axes()[pop]
        k = _independent(Zc)
        if k < 2.0:                                                         # один код — распределения приманок нет
            return 0.0, bound
        g = max(TWO_SIGMA, float(np.sqrt(2.0 * np.log(k))))
        bound = g / float(np.sqrt(2.0 * self.n))
        b = (Zc.conj() @ c).real / self.n
        med = b.median()
        return float(med), max(bound, float(med + g * 1.4826 * (b - med).abs().median()))

    def explain(self, area: int, cue, floor: "int | None" = None) -> tuple:
        """ПОДСКАЗКА ИЗ ПОКОЯ (L3; `_identify`): точный код звучит из покоя (дверь кладёт слово раньше звука). Только чтение.
        → (ведущая | None, доля, припомнилась ли)."""
        pop = self.live & (self.area == area)
        if floor is not None:
            pop &= self.lvl == float(floor)
        _rows, r, e, same = self._identify(pop.nonzero().flatten(), cue)
        return (None, 0.0, False) if r is None else (self._key_at[r], e, same)

    # ── запросы подсказкой (L2, только чтение) ──
    def surfaced(self, cue, floor: int, besides=()) -> list:
        """ЧТО ВСПЛЫЛО: целые этажа `floor`, выжившие под подсказкой (часть восстанавливает целое — Marr 1971), кроме
        `besides`. → [(целое, присутствие)] ↓."""
        pop = self.live & (self.area == CHUNK) & (self.lvl == float(floor))
        for k in besides:
            if k in self:
                pop[self._r(k)] = False
        rows, _b, _u, a = self._settle(pop.nonzero().flatten(), self._cue(cue))
        return sorted(((self._key_at[int(r)], float(v)) for r, v in zip(rows.tolist(), a.tolist()) if v > 0.0),
                      key=lambda kv: -kv[1])

    def tuned(self, area: int, cues) -> np.ndarray:
        """ШАБЛОН ВНИМАНИЯ (Desimone & Duncan 1995): резонанс подсказок с тем, что держит мысль области, в меру того, как
        крепко она держит; мысль ничего не держит — единицы. → (k,) ∈ [0, 1]."""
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

    # ── L4–L8, L10: зерно — два графа (до входа мира и после) ──
    def _grain_law(self):
        from house.device import capture
        torch, dev = torch_device()
        cap = self.x.shape[0]
        keep = float(np.exp(-GRAIN_S / TAU_S))
        room = self.n * (1.0 - keep * keep)                              # подача одной полной сборки, |H|²/n = 1
        J0 = self.x_min * (1.0 - keep) / GRAIN_S                          # отдача сборки на полу — полунасыщение накачки
        rec = float(np.exp(-GRAIN_S / TAU_REC_S))
        moments = GRAIN_S / MOMENT_S
        zeros = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dev)  # noqa: E731
        a = SimpleNamespace(free=zeros(cap), aff=zeros(cap), aff_at=(), p=zeros(dt=torch.float64), rand=zeros(
            self.n, dt=torch.float64), k=zeros(), out=None, graph=None)
        b = SimpleNamespace(H=torch.zeros_like(self.H), alpha=zeros(cap), xs=zeros(cap), expl=zeros(cap), out=None,
                            graph=None)

        def before(io):                                                   # L4, L5
            x0, geo = self.x.clone(), self._geo
            W = self.E + self.A + geo.V.T                                 # части подают целому, целое частям — нет
            w = W * W / W.sum(0).clamp_min(1e-12)[None, :]
            self.P.copy_(w / w.sum(1, keepdim=True).clamp_min(1e-12))
            awake = 1.0 - (geo.whole.T @ self.f) / geo.whole_n
            out = x0 * awake * ((1.0 - keep) / GRAIN_S)
            fm = (self.f * geo.live).sum() / geo.live.sum().clamp_min(1.0)
            homeo = torch.where(self.f > 0, fm / (fm + self.f).clamp_min(1e-12), torch.ones_like(self.f))
            lift = 1.0 + (geo.V.T @ (x0 * awake)).clamp(max=1.0)          # целое открывает приём частей своим выходом
            gate = io.free * (1.0 - x0) * (1.0 - self.dep) * homeo * awake * lift / (1.0 + io.p)
            o = (self.Z.conj() @ self.H).real / self.n
            J = (self.P.T @ out + J0 * (io.aff - o.clamp(min=0.0) / self.x_min).clamp(min=0.0)) * gate
            through = (self.P.T @ (out * self.ign)) * gate
            Jd = J * geo.drive                                            # волну пишут части; целое её читает
            jj = (Jd * Jd).sum()
            s = jj / (jj + J0 * J0)
            D = self.Z.T @ (Jd * GRAIN_S).to(self.Z.dtype)
            kH = self.H * keep
            dd, bb = D.abs().pow(2).sum(), (kH.conj() * D).real.sum()
            g = torch.where(dd > 0, (torch.sqrt(bb * bb + dd * room * s) - bb) / dd.clamp_min(1e-30), torch.zeros_like(dd))
            bar = TWO_SIGMA * torch.sqrt((1.0 - s) / (2.0 * self.n))       # 2σ флуктуации на код
            noise = torch.exp(1j * TWO_PI * io.rand) * torch.sqrt((1.0 - s) * room / self.n).double()
            # маршрут подачи — чтение подачи: копится с утечкой волны; выше флуктуации — через прежние зажигания (1) или
            #   ведомо (2), ниже — 0; ничего не пришло через зажигания — не продолжение (тело, предсказанная нагрузка)
            self.pull.copy_(self.pull * keep + J * (GRAIN_S * g))
            route = (self.pull > bar).to(torch.int8) * (1 + (2.0 * through <= J).to(torch.int8))
            return x0, route, kH + D * g + noise.to(self.H.dtype)

        def after(io):                                                    # L2 присутствие, L6–L8, L10
            x0, route, _H = a.out
            self.H.copy_(io.H)
            u0 = self.u.clone()                                           # предсказание — мембрана до прихода
            x = self._presence(io.H)
            self.x.copy_(x)
            held, around = x * io.expl, self.trace * self._geo.place            # со-возбуждение: держали один вид вместе (Хебб)
            self.K.add_((torch.outer(held, held) + torch.outer(held, around) + torch.outer(around, held)) * moments)
            geo = self._geo
            spent = (x + geo.V @ x).clamp(max=1.0)
            self.f.copy_((self.f * FATIGUE_KEEP ** moments + spent * moments * (1.0 - FATIGUE_KEEP)).clamp(max=1.0))
            self.dep.copy_((self.dep + HALF_SATURATED * x * (1.0 - self.dep) * moments
                            - self.dep * (GRAIN_S / TAU_REC_S)).clamp(0.0, 1.0))
            alpha = io.alpha * (1.0 - u0.clamp(0.0, 1.0))
            ev = (alpha > 0.0).to(x.dtype)
            sounding = (1.0 - a.free) * geo.live
            self.E.add_(self.ctx[:, None] * geo.same * alpha[None, :])
            co = self.trace[:, None] * geo.same
            dA = co * ((x - x0).clamp(min=0.0) * alpha / co.sum(0).clamp_min(1e-12))[None, :]
            self.A.add_(dA + dA.T)
            closed = (geo.V.T @ ev).clamp(max=1.0)                        # прозвучавшее целое закрывает цепь частей
            for tr, kp, other in ((self.ctx, geo.ckeep, (geo.same @ alpha).clamp(max=1.0)), (self.trace, geo.tkeep, 0.0)):
                t1 = tr * kp * (1.0 - other) * (1.0 - closed)
                t1 = t1 * (t1 >= self.x_min)                              # след ниже пола слышимости — вне
                tr.copy_(torch.maximum(t1 + ev * (1.0 - t1), sounding))
            self.last.copy_(torch.where(ev > 0.0, a.k.expand_as(self.last), self.last))
            io.xs.add_(x)
            lit = (x0 <= 0.0) & (x > 0.0) & (a.free > 0.0) & (self.ign < self.x_min)
            self.ign.copy_(torch.where(lit, torch.ones_like(x), self.ign * rec))
            return lit.to(torch.int8) * (1 + route)

        a.body, b.body = before, after
        capture(a, before, (self.P, self.pull))
        capture(b, after, (self.H, self.u, self.x, self.K, self.f, self.dep, self.E, self.A, self.trace, self.ctx,
                           self.ign, self.last, b.xs))
        return a, b

    # ── L9 сумма ──
    def _explained(self, on) -> dict:
        """ТОЖДЕСТВО ВИДА ИЗ ПОКОЯ (L3) — что достроит вид сам: его впитанная сумма (пока пуста — то, что он предъявляет)
        звучит своей популяции из покоя, без самого ребёнка (он объяснил бы свою подсказку целиком); держимое прежде не узнаёт.
        Выжившие выше шанса и ребёнок — кого вид объясняет. → {строка входа: (маска, ведущая | None, доля, припомнилась
        ли)}."""
        torch, _dev = torch_device()
        out = {}
        for r, _k0, _k1, zin, _dream in on:
            if zin is None or int(self.area[r]) == WORD:
                continue
            pop = self.live & (self.area == self.area[r])
            pop[r] = False
            cue = self.lex[r] if bool((self.lex[r].abs() > 0).any()) else zin
            rows, lead, e, same = self._identify(pop.nonzero().flatten(), cue)
            mask = torch.zeros_like(self.live)
            mask[rows] = True
            mask[r] = True
            out[r] = (mask, lead, e, same)
        return out

    def _instar(self, on, xs, seen: dict) -> None:
        """L9 — сумма впитывает во времени: вид, что вход предъявляет сейчас, весом присутствия × Δ/τ. Вид (вход, что всегда
        новое событие) впитывает КАЖДАЯ, кого он объясняет (`seen`: тождество из покоя), — долей времени, что держала его;
        связь ребёнка — ведущая этого тождества и её доля. Строение — по L12: днём неузнанный вид вещи — эпизод (`_new`),
        ночью эпизод, не узнанный строением коры, захватывает лабильный след, что его впитал (повтор); у речи помеченная,
        впитавшая чужое, захвачена, лишь если оно не припомнилось (новизна). Слово впитывает лишь свой звук. Волны — углы
        сумм на конце входа. Вход своей волной (место) суммы не копит."""
        torch, _dev = torch_device()
        ended = False
        for r, _k0, k1, zin, dream in on:
            ended |= self._k >= k1
            if zin is None:
                continue
            area = int(self.area[r])
            if area == WORD:
                w = torch.zeros_like(xs)
                w[r] = xs[r]
            else:
                w = xs * seen[r][0].to(xs.dtype)
            w = w * (GRAIN_S / TAU_S)
            self.lex += w.to(self.lex.dtype)[:, None] * zin[None, :]
            self.wt += w
            if area == WORD:
                continue
            _mask, lead, e, same = seen[r]
            key = self._key_at[r]
            if lead is not None:
                self.link[key] = (self._key_at[lead], e)
            if area != THING:
                if not same:                                              # речь: неузнанное захватывает впитавших
                    others = (w > 0.0) & self.live
                    others[r] = False
                    self.tag[others] = 0.0
            elif dream:
                if not (same and lead is not None and float(self.tag[lead]) <= 0.0):   # ночь: не узнанное корой —
                    others = (w > 0.0) & self.live                        #   повтор захватывает объяснивший его след
                    others[r] = False
                    self.tag[others] = 0.0
            elif same:
                self._new.discard(key)
            else:
                self._new.add(key)                                        # день: неузнанный вид вещи — эпизод
        if ended:
            has = self.live & (self.wt > 0.0)
            z = self.lex / self.lex.abs().clamp_min(1e-12)
            moved = has & ((z - self.Z).abs().amax(1) > 1e-3)
            if bool(moved.any()):
                self.Z[moved] = z[moved]
                self._restructure()

    # ── жизнь зёрнами ──
    def live_to(self, t: float, pressure: float = 0.0) -> list:
        """Среда живёт до `t` зёрнами: вход мира держит резонанс своих сборок единицей, тело тянет афферентом, давление сна
        делит приём. → [(с мира, [(сборка, 1 искра · 2 продолжает · 3 ведомо)])]."""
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
        out = []
        holds = torch.ones_like(self.live)                                # кончившийся вход держится, пока держится сборка
        while self._k < k_to:
            world = {b for s in self._src + self._aff for b in (s[1], s[2])}
            aging = (self._k // AGE_GRAINS + 1) * AGE_GRAINS
            k_next = min([b for b in world | {aging} if self._k < b < k_to], default=k_to)
            on = [s for s in self._src if s[1] <= self._k < s[2]]
            ci = torch.as_tensor(sorted({s[0] for s in on}), dtype=torch.int64, device=dev)
            free = self.live.float()
            free[ci] = 0.0
            Zs = self.Z[ci]
            starts = {s[0] for s in self._src if s[1] == self._k}
            new = torch.as_tensor([self._surprise(int(r)) if int(r) in starts else 0.0 for r in ci.tolist()],
                                  dtype=after.alpha.dtype, device=dev) * self._heft(ci)
            Gi = torch.linalg.pinv((Zs.conj() @ Zs.T).real / self.n, hermitian=True)
            body: dict = {}
            for r, k0, k1, s in self._aff:
                if k0 <= self._k < k1:
                    body[r] = (body[r] if r in body else 0.0) + s
            held = tuple(sorted((r, min(float(np.sqrt(self.n)), s)) for r, s in body.items()))
            if held != before.aff_at:
                v = np.zeros(before.aff.shape[0], dtype=np.float32)
                for r, s in held:
                    v[r] = s
                before.aff.copy_(torch.from_numpy(v))
                before.aff_at = held
            before.free.copy_(free)
            self._gate()
            seen = self._explained(on)
            after.expl.zero_()
            for m, _lead, _e, _same in seen.values():
                after.expl.copy_(torch.maximum(after.expl, m.to(after.expl.dtype)))
            after.xs.zero_()
            k_seg, lit = self._k, []
            for s in self._src:
                if s[2] == k_seg:
                    holds[s[0]] = True
            for k in range(self._k, k_next):
                gen = torch.Generator(device=dev).manual_seed(self._seed * 1_000_003 + k + 1)   # фазы флуктуации — зерно ⊕ сид
                before.rand.copy_(torch.rand(self.n, generator=gen, device=dev, dtype=torch.float64))
                before.k.fill_(float(k))
                H = replay(before)[-1]
                o = (Zs.conj() @ H).real / self.n
                after.H.copy_(H + Zs.T @ (Gi @ (1.0 - o)).to(self.Z.dtype))
                after.alpha.zero_()
                if k == k_seg:
                    after.alpha[ci] = new
                lit.append(replay(after).clone())
                holds &= self.x > 0.0
            self._k = k_next
            self._instar(on, after.xs, seen)
            codes = torch.stack(lit).cpu().numpy()                        # ключи — до того, как ушедшее уйдёт
            out += [((k_seg + i + 1) * GRAIN_S, [(self._key_at[j], int(row[j])) for j in np.flatnonzero(row)])
                    for i, row in enumerate(codes)]
            h = holds.cpu().numpy()
            self._src = [s for s in self._src if s[2] >= self._k or h[s[0]]]
            self._aff = [s for s in self._aff if s[2] > self._k]
            if k_next in world:
                self._sweep()
            if self._k % AGE_GRAINS == 0:
                self._age(AGE_GRAINS * GRAIN_S)
            self._flow()
        return out

    def _surprise(self, r: int) -> float:
        """Неожиданность начала входа поверх своей мембраны (её граф берёт сам): первый взгляд-ребёнок вещи судится
        предсказанием той, что его объясняет, — поле ждало её, не новую строку; новое слово, похожее звуком, — новое, его
        неожиданность полная. → множитель силы события."""
        k = self._key_at[r]
        if int(self.area[r]) != THING or float(self.last[r]) >= 0.0 or k not in self.link or self.link[k][0] not in self:
            return 1.0
        p = float(self.u[self._r(self.link[k][0])].clamp(0.0, 1.0))
        return (1.0 - p) / max(1.0 - float(self.u[r].clamp(0.0, 1.0)), 1e-6)

    # ── L11 синапс: лестница сосудов ──
    def _ladder(self, dt: float):
        """Пропагатор лестницы за `dt` с — exp(M·dt), M из ёмкостей и проводимостей ступеней. → (LADDER, LADDER)."""
        torch, dev = torch_device()
        C = 2.0 ** np.arange(LADDER)
        g = 4.0 ** -np.arange(LADDER) / TAU_PTP_S                # g[k] — ступень k ↔ k + 1; у последней — наружу
        M = np.diag(-(g + np.concatenate([[0.0], g[:-1]])) / C)
        M += np.diag(g[:-1] / C[1:], -1) + np.diag(g[:-1] / C[:-1], 1)
        return torch.linalg.matrix_exp(torch.as_tensor(M * float(dt))).to(device=dev, dtype=torch.float32)

    def _sleep(self, slept: float) -> None:
        """СОН: часы сна проходят по лестнице (L11); со-удержание, где за всю жизнь воды меньше одной записи (ни разу не
        подкреплено), уходит — повторённое остаётся (Benna & Fusi 2016; Tononi & Cirelli 2014); «раньше» не режется: одно
        называние переживает ночь."""
        torch, _dev = torch_device()
        self._age(slept)
        C = torch.as_tensor(2.0 ** np.arange(1, LADDER), dtype=self.A.dtype, device=self.A.device)
        kept = (self.A + torch.tensordot(C, self.Adeep, dims=([0], [0])) >= 1.0).to(self.A.dtype)
        self.A.mul_(kept)
        self.Adeep.mul_(kept[None])

    def _age(self, dt: float) -> None:
        """Синапсы стареют за `dt` с: вес «раньше», со-удержания и со-возбуждения перетекает по лестнице сосудов (L11)."""
        torch, _dev = torch_device()
        phi = self._ladder(dt)
        for M, deep in ((self.E, self.Edeep), (self.A, self.Adeep), (self.K, self.Kdeep)):
            S = torch.tensordot(phi, torch.cat([M[None], deep]), dims=([1], [0]))
            M.copy_(S[0])
            deep.copy_(S[1:])
        self._bond()

    def _bond(self) -> None:
        """Связь в присутствии из воды со-возбуждения (L2, L11): m = Σ C_k u_k по лестнице K; по своей области
        K̂_ij = m_ij/(1 + Σ_j m_ij) — весь приём сборки ниже единицы (возбуждение семьи не разносит поле), диагональ — её
        самосвязь; перекрёстная вода (с другими областями) — где сборка бывала."""
        torch, _dev = torch_device()
        C = torch.as_tensor(2.0 ** np.arange(1, LADDER), dtype=self.K.dtype, device=self.K.device)
        m = self.K + torch.tensordot(C, self.Kdeep, dims=([0], [0]))
        own = (self.area[:, None] == self.area[None, :]).to(m.dtype)
        mo = m * own
        Kc = mo / (1.0 + mo.sum(1, keepdim=True))
        Zc = (self.Z - self._axes()) * self.live.to(self.x.dtype)[:, None]
        neff = torch.full_like(Kc[:, 0], 2.0)                              # независимых кодов в области строки (L3)
        for ar in torch.unique(self.area[self.live]).tolist():
            rows = self.live & (self.area == ar)
            neff = torch.where(self.area == ar, torch.full_like(neff, max(2.0, _independent(Zc[rows]))), neff)
        g = torch.clamp(torch.sqrt(2.0 * torch.log(neff)), min=TWO_SIGMA)
        mates = (own > 0.0) & self.live[:, None] & self.live[None, :]
        mates.fill_diagonal_(False)
        S = torch.where(mates, ((Zc.conj() @ Zc.T).real / self.n).to(m.dtype), torch.full_like(m, float("nan")))
        med = _row_median(S)                                               # отклики популяции на код строки (L3)
        spread = 1.4826 * _row_median((S - med[:, None]).abs())
        chance = torch.maximum(g / float(np.sqrt(2.0 * self.n)), torch.nan_to_num(med + g * spread, nan=0.0))
        cap = (1.0 - 2.0 * chance).clamp(min=0.0)                          # сила не достраивает того, что не выше приманок
        total = Kc.sum(1)
        self.Kc.copy_(Kc * torch.where(total > cap, cap / total.clamp_min(1e-12), torch.ones_like(total))[:, None])
        self.Km.copy_(m - mo)
        self.Kg.copy_(self.Kc)

    def _context(self, rows):
        """КОНТЕКСТ строк `rows` (L2, L3): c_i = cos(m_i, t) — вода i с клетками места против следа клеток сейчас
        (временной контекст — сходство контекстов без масштаба, Howard & Kahana 2002); следа места нет или воды с местом нет —
        1. → (k,) ∈ [0, 1]."""
        torch, _dev = torch_device()
        near = self.trace * (self.live & (self.area == PLACE)).to(self.trace.dtype)     # след клеток места сейчас
        Km = self.Km[rows]
        size = torch.linalg.vector_norm(Km, dim=1)
        if not bool((near > 0.0).any()):
            return torch.ones_like(size)
        return torch.where(size > 0.0, (Km @ near) / (size * torch.linalg.vector_norm(near)).clamp_min(1e-12),
                           torch.ones_like(size)).clamp(0.0, 1.0)

    def _gate(self) -> None:
        """СИЛА В СВОЁМ КОНТЕКСТЕ (L2): K̂ строки i — множителем её контекста c_i (`_context`)."""
        self.Kg.copy_(self.Kc * self._context(slice(None))[:, None])
