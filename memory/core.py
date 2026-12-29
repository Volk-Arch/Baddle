"""Волновое ЯДРО среды мысли (`WaveCore`) — 10D золотой квазикристалл Z[τ]¹⁰ БЕЗ матриц синапсов M×M.

Порядок `ME`, совместность `MA`, контекст `MK` и моторный отклик `MM` живут в локальных комплексных
связях 10D кристалла формы `(LADDER, n, k)`. Размер каждого слоя фиксирован при заданной геометрии.

    Запись A → B в кристалл:     M[0, q, s] += conj(hop(A)[nbr[q, s]]) · B[q]
    Чтение волны по подсказке A: y[q] = (1/k) Σ_s M[0, q, s] · hop(A)[nbr[q, s]]
    Обратная волна:              U† (шаг кристалла назад) + сопряжённое чтение связей.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from house.device import torch_device
from house.laws import FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, TWO_PI, TWO_SIGMA, cancellation_gain, stein
from memory import echo, parallel_bonds, timewaves
from memory.competition import compete
from memory.crystal import EAR, EYE, SKIN, K_BONDS, N_UNITS, ScatteringPort  # noqa: F401

if TYPE_CHECKING:
    from torch import Tensor

TAU_S = 1.5
GRAIN_S = 0.03
_GRAIN_EPS = 1e-6
TAU_REC_S = 0.8
_M_STEPS = int(round(GRAIN_S / (0.25 * 0.01)))
LADDER = 5
TAU_PTP_S = 60.0
_KEEP = float(np.exp(-GRAIN_S / TAU_S))
_TRANSMIT = float(np.sqrt(1. - _KEEP**2))
_RECOVER = float(np.exp(-GRAIN_S / TAU_REC_S))
AGE_GRAINS = int(round(1.0 / GRAIN_S))   # старение 5-ступенчатой лестницы раз в 1 с мира (τ_PTP=60 с → точность 99.98%, в 5× быстрее!)
_R: dict = {}

_AREAS = ("слово:", "вещь:", "chunk:", "тело:", "место:", "мотор:")
WORD, THING, CHUNK, BODY, PLACE, MOTOR, OTHER = range(7)


class _Front(NamedTuple):
    """Только последний живой контакт. В долговременную память не входит."""
    raw: Tensor | int
    observed: Tensor
    source: Tensor
    scatter: Tensor | float
    modes: list[Tensor]
    diffracted: Tensor


def grain_of(t: float) -> int:
    """Час мира `t` → зерно, в котором он лежит."""
    return int(np.floor(float(t) / GRAIN_S + _GRAIN_EPS))


def grain_edge(t: float) -> float:
    """Continuous grain coordinate with the same boundary tolerance as grain_of."""
    k = float(t) / GRAIN_S
    return round(k) if abs(k - round(k)) < _GRAIN_EPS else k


def grain_weights(t0: float, t1: float, count: int):
    """Доли каждого зерна, занятые равными отсчётами интервала [t0, t1).
    Сумма долей неполного зерна меньше единицы. Остаток даст соседний пакет.
    """
    if count < 1 or not (np.isfinite(t0) and np.isfinite(t1) and t0 <= t1):
        raise ValueError("Expected a finite ordered interval and a positive sample count")
    if t0 == t1:
        return
    edges = np.linspace(t0, t1, count + 1) / GRAIN_S
    nearest = np.rint(edges)
    edges = np.where(np.abs(edges - nearest) < _GRAIN_EPS, nearest, edges)
    for k in range(int(np.floor(edges[0])), int(np.ceil(edges[-1]))):
        yield k, np.maximum(0., np.minimum(edges[1:], k + 1) - np.maximum(edges[:-1], k))


class MotorCoupling(NamedTuple):
    channels: tuple
    winding: Tensor
    reference_power: Tensor


class MotionReturn(NamedTuple):
    """Оба выхода встречи в координатах связей, до проекции к органам."""
    observed: Tensor
    expected: Tensor
    cancelled: Tensor
    optical: Tensor | None = None

    @property
    def residual(self):
        return self.observed - self.cancelled

    @property
    def unmet(self):
        return self.expected - self.cancelled

    @property
    def error(self):
        return self.observed - self.expected


class Core:
    """Волновые законы среды (`WaveCore`); состояние, записи и чтения — `memory/field.BeliefCore`."""

    def replay_echo(self, r: int, max_steps: int | None = None) -> list[int]:
        """Последовательность из волны MC и глубины причинной цепи."""
        return echo.peaks(self, r, max_steps)[0].tolist() if r in self._spectral else []

    # ── Примитивы волновой памяти на связях 10D кристалла (0 матриц M×M!) ──
    def _new_trace(self, *components):
        shape = (*components, self.n, self._lat.k)
        return self.H.new_zeros((LADDER, *shape)), self.H.new_zeros(shape)

    def _bond_write(self, bonds, src_wave, dst_wave):
        u = self._lat.hop(src_wave)
        current = timewaves.bond_current(u, dst_wave, self._lat.nbr)
        return current if bonds is None else bonds.add_(current)

    @staticmethod
    def _bond_power(bonds):
        """Мощность отклика каждого узла на k независимых единичных фаз."""
        return bonds.norm(dim=-1).square() / bonds.shape[-1]**2

    def _deposit(self, M0, M_tot, delta):
        """На одну квадратуру приходится половина мощности быстрого слоя узла."""
        load = self._bond_power(M0)[..., None] / 2
        M_tot.add_(timewaves.deform(M0, delta, load))

    def _sense_write(self, *, association=None, order=None):
        """Обе компоненты одного фронта. Нагрузка диагональна в базисе совместности и порядка."""
        for i, current in enumerate((association, order)):
            if current is not None:
                self._deposit(self._sensory[0, i], self._sensory_tot[i], current)

    def _bond_write_both(self, M0, M_tot, src_wave, dst_wave) -> None:
        self._deposit(M0, M_tot, self._bond_write(None, src_wave, dst_wave))

    def _row_phase(self, r: int):
        """Уникальная ортогональная фазовая метка сборки по её постоянному ключу `key` (не по индексу слота `r`!),
        чтобы переиспользование освобождённого слота `r` после `_release()` НИКОГДА не сталкивало в 10D кристалле
        (`MC`, `MK`, `ME`) новую сборку со старой."""
        ri = int(r)
        key = self._key_at[ri] if 0 <= ri < len(self._key_at) and self._key_at[ri] is not None else f"row:{ri}"
        hit = self._rp_cache.get(key)
        if hit is not None:
            return hit
        import hashlib
        torch, dev = torch_device()
        h64 = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")
        seed = (self._seed * 1315423911 ^ h64) & 0x7FFFFFFFFFFFFFFF
        gen = torch.Generator(device=dev).manual_seed(seed)
        hit = self._rp_cache[key] = torch.exp(1j * TWO_PI * torch.rand(self.n, generator=gen, device=dev, dtype=torch.float32)).to(torch.complex64)
        return hit

    def pulse(self, wave, adjoint=False):
        """MP·G по конусу или G†·MP† по тем же рёбрам при обратном чтении."""
        lat = self._lat
        out = wave.new_zeros(wave.shape)
        if adjoint:
            out.index_add_(-1, lat.past, wave[..., lat.future] * self.MP.conj())
            return lat.order(out, adjoint=True)
        out.index_add_(-1, lat.future, lat.order(wave)[..., lat.past] * self.MP)
        return out

    def free_current(self, wave):
        """Мгновенный ток замкнутого поля при фиксированной памяти, в единицах ω.

        Для порядка берём разность ходов, для совместности — сумму с поворотом
        на четверть периода. Тогда K† = −K и Re⟨H, KH⟩ = 0 для любого H.
        """
        lat = self._lat
        bonds = self._ME_tot - 1j * self._MA_tot
        # До выделения фазы hop линеен. На пути назад нужен и сопряжённый сбор.
        forward = lat.front(wave) + self._read_hop(bonds, lat.gather(wave))
        back = self._bond_read_back(bonds, wave)
        reverse = lat.front(wave, adjoint=True) + self._gather_back(back)
        # Порядок уже задаёт ток пустого кристалла. От геометрии берём
        # только изменение −i(Y(d)−Y₀). Для взаимной проводимости оно косоэрмитово.
        return (forward - reverse) * .5 + lat.induced(wave, self.medium.area)

    def _bond_read(self, M_layer, src_wave):
        """Чтение волны-отклика из кристаллических связей `M_layer (n, k)` по подсказке `src_wave (n,)`."""
        return self._read_hop(M_layer, self._lat.hop(src_wave))

    def _read_hop(self, bonds, u):
        return (bonds * u[self._lat.nbr]).sum(dim=1) / self._lat.k

    def _bond_read_back(self, M_layer, dst_wave):
        """Обратное чтение причин из направленного слоя `M_layer (n, k)` без хранения `M^T`!
        Если в `M` записано `conj(u_src[nbr[i, j]]) * dst[i]`, то `conj(M) * dst[:, None]`,
        рассеянное по `nbr`, восстанавливает волну `u_src = hop(src)` (облако причин `dst`)."""
        return self._scatter_bonds(M_layer.conj() * dst_wave[:, None]) / self._lat.k

    def _scatter_bonds(self, currents):
        out = currents.new_zeros(self.n)
        return out.scatter_add_(0, self._lat.nbr.reshape(-1), currents.reshape(-1))

    def _gather_back(self, u):
        return self._scatter_bonds(self._lat.w_hop * u[:, None])

    @staticmethod
    def _gain(signal, reply):
        """Доля встречной волны, минимизирующая энергию остатка без усиления ответа."""
        power = reply.abs().square().sum()
        return cancellation_gain((signal.conj() @ reply).real, power)

    def _cancelled(self, signal, reply):
        """Только согласованная часть встречной волны, без усиления."""
        return self._gain(signal, reply) * reply

    def _resonance(self, expected, modes, observed, *, absorbed=None):
        """В каждой моде встречаются доли действительно пришедших волн.
        Вклад контакта уже несёт амплитуду. Дробление его на несколько
        синфазных контактов не меняет долю, которую они могут вернуть.
        """
        if not modes:
            return expected * 0
        torch, _ = torch_device()
        v = torch.stack(modes)
        incident = (v.conj() @ observed).real
        # При убывании контакта обе проекции меняют знак. Если встречные
        # контакты взаимно стёрлись, их отдельная доля неразличима.
        # На уровне шума одной квадратуры остаётся общая доля фронта.
        noise = .5 * v.abs().square().mean(1) * observed.norm().square()
        power = incident.square()
        common = self._gain(expected, observed)
        overlap = (v.conj() @ expected).real
        local = cancellation_gain(overlap * incident, power)
        share = common + cancellation_gain(power, noise) * (local - common)
        if absorbed is not None:
            # Шум ограничивает различимость ожидания. Уже отданную
            # амплитуду каждой моды считаем полностью и на ярком фоне.
            spent = (v.conj() @ absorbed).real
            share = torch.minimum(share, 1. - cancellation_gain(spent * incident, power))
        reply = v.T @ share.to(v.dtype)
        return self._cancelled(observed, self._cancelled(expected, reply))

    def _round_trip(self, M, r):
        """Сопряжённое чтение и возврат через другие концы тех же связей."""
        back = M.conj() * r[:, None]
        cause = self._scatter_bonds(back) / self._lat.k
        # Вклад i → j → i вычитаем до суммирования. Узел i предсказывают только другие узлы.
        others = cause[self._lat.nbr]
        others.sub_(back.div_(self._lat.k))
        reply = others.mul_(M).mean(1)
        return cause, reply

    def counterwave(self, wave, prediction=None):
        """Чтение MA без записи. Возвращает остаток входа, причину в координатах hop и остаток после возврата."""
        r = wave if prediction is None else wave - self._cancelled(wave, prediction)
        cause, reply = self._round_trip(self._MA_tot, r)
        a = self._gain(r, reply)
        return r, a * cause, r - a * reply

    def familiarity(self, wave) -> dict:
        """Узнавание по глубоким слоям без общего эха геометрии hop."""
        if self._deep is None:
            bonds = self._mix(self._capacity[1:], self.MA[1:] + self.MK[1:])
            # Вычитаем проекцию на обратный ход i → j → i, общий для независимых входов.
            back = self._lat.reverse
            gain = (bonds.real * back).sum() / back.square().sum().clamp_min(1e-12)
            self._deep = bonds - gain * back
        z = self._cue(wave)
        reply = self._bond_read(self._deep, z)
        match = (z.conj() @ reply).real
        score = float(match * float(np.sqrt(2.)) / reply.norm().clamp_min(1e-12))
        return dict(deep=float(match / self.n), z_score=score,
                    deja_vu=bool(score > np.sqrt(2 * np.log(self.n))))

    # ── Префронтальная кора (PFC) на 10D кристалле: 1) ролевой binding, 2) абстрактные правила MR, 3) целеудержание H_goal ──

    def role_signature(self, keys: list[str]):
        """Та же волна, что возникает на слух при этом порядке событий."""
        rows = [self._r(k) for k in keys if k in self]
        field = self.H * 0
        for r in reversed(rows):
            field = self._advance.conj() * field + self.Z[r]
        return self._cue(field) if rows else field

    def read_position(self, chunk_key: str, pos: int, area: int = WORD) -> "tuple[str | None, float, float]":
        """Прямое O(1) позиционное внимание в свёрнутом чанке (`copy-задача`: «какое слово было pos-м?»).

        Развязывает позицию `pos` (0-индекс) из волны `Z[chunk]` унитарным сопряжением `D^pos`
        и возвращает `(ключ_победителя, резонанс, видность)`. Не требует прокрутки всей цепочки `replay_echo`.
        """
        from house.laws import visibility
        torch, _dev = torch_device()
        if chunk_key not in self or int(pos) < 0:
            return None, 0.0, 0.0
        m = self._m
        pop = (self.live[:m] & (self.area[:m] == int(area))).nonzero().flatten()
        if pop.numel() == 0:
            return None, 0.0, 0.0
        z_ch = self.Z[self._r(chunk_key)]
        q_pos = z_ch * self._advance ** int(pos)
        sc = (self.Z[pop].conj() @ q_pos).real / self.n
        k2 = min(2, int(pop.numel()))
        top = torch.topk(sc, k2)
        s1 = float(top.values[0])
        s2 = float(top.values[1]) if k2 > 1 else 0.0
        vis = visibility(s1, s2)
        thr = 2.0 / float(np.sqrt(2.0 * self.n))
        if s1 <= thr:
            return None, round(s1, 4), 0.0
        return self._key_at[int(pop[int(top.indices[0])])], round(s1, 4), round(vis, 4)

    def _attend_axis_scores(self, q, Z_pop, threshold):
        """На следующий шаг проходит только отклик сверх шума и эха подсказки."""
        scores, energy = {}, {}

        def read(axis, wave):
            response = self._projection(self._residual(q, wave), Z_pop)
            response = (response - threshold * wave.norm() * self.x_min).clamp_min(0)
            amplitude = response.norm()
            scores[axis] = response / amplitude.clamp_min(1e-12)
            energy[axis] = float(amplitude)

        read("content", self._bond_read(self._MA_tot, q))
        read("causal", self._bond_read(self._ME_tot, q))
        forward = scores["causal"].to(q.dtype) @ Z_pop
        read("causal2", self._bond_read(self._ME_tot, forward))
        context = forward + scores["content"].to(q.dtype) @ Z_pop
        read("rule", self._rule_response(context) if self.MR is not None else q * 0)
        return scores, energy

    def _attend_axis_weights(self, q, axis_en: dict[str, float]) -> np.ndarray:
        """Эмерджентные веса 4 осей внимания из 5-го уровня (`_att_theta` + волновой гейт `_att_gate @ q`)."""
        axes = self._att_axes
        gate_raw = ((self._att_gate.conj() @ q).real / float(self.n)).detach().cpu().numpy().astype(np.float32)
        en = np.asarray([1.0 if axis_en.get(ax, 0.0) > 1e-6 else 0.0 for ax in axes], dtype=np.float32)
        logits = self._att_theta.astype(np.float32) + 4.0 * gate_raw
        w = np.exp(np.clip(logits - float(logits.max()), -8.0, 0.0)) * en
        s = float(w.sum())
        return (w / s).astype(np.float32) if s > 1e-9 else np.full(len(axes), 1.0 / len(axes), dtype=np.float32)


    def attend(
        self,
        cue,
        area: int = WORD,
        *,
        mode: str = "auto",
        pos: int | None = None,
        sharpness: float | None = None,
        abstain_threshold: float = 0.05,
        top_k: int = 8,
    ) -> dict:
        """Кристалл-нативное взвешенное внимание без softmax + 5-й уровень обучения (`mode="auto"`).

        При `mode="auto"` сам смешивает 4 оси (`content` MA, `causal` ME, `causal2` ME², `rule` MR)
        обучаемыми весами 5-го уровня (`_att_theta` + волновой контекстный гейт `_att_gate @ cue`).
        Также поддерживает явные режимы `"causal"`, `"content"`, `"causal2"`, `"rule"`, `"both"`, `"positional"`
        (при `mode="positional"` с `pos=k` развязывает `k`-ю позицию из свёрнутого чанка через `D^k`).
        """
        from house.laws import visibility
        torch, dev = torch_device()
        zero_w = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        empty = {"wave": zero_w, "weights": [], "visibility": 0.0, "abstain": True,
                 "energy": 0.0, "axis_weights": {}, "meta_plasticity": round(float(self._meta_plasticity), 3)}
        self._att_last = None
        m = self._m
        if m == 0:
            return empty
        pop = (self.live[:m] & (self.area[:m] == int(area))).nonzero().flatten()
        if pop.numel() == 0:
            return empty
        cue_key = cue if isinstance(cue, str) and cue in self else None
        q = self.Z[self._r(cue_key)] if cue_key is not None else self._cue(cue)
        Z_pop = self.Z[pop]
        sigma_n = TWO_SIGMA / float(np.sqrt(2.0 * self.n))
        p_use = float(self._att_sharp if sharpness is None else sharpness)

        if mode == "auto":
            ax_sc, ax_en = self._attend_axis_scores(q, Z_pop, abstain_threshold)
            w_ax = self._attend_axis_weights(q, ax_en)
            raw = torch.zeros(int(pop.numel()), dtype=torch.float32, device=dev)
            y_nrm_rel = 0.0
            for idx_a, ax in enumerate(self._att_axes):
                wa = float(w_ax[idx_a])
                if wa > 1e-5 and ax_en[ax] > 1e-6:
                    raw = raw + wa * ax_sc[ax]
                    y_nrm_rel += wa * ax_en[ax]
            ax_w_dict = {ax: round(float(w_ax[i]), 4) for i, ax in enumerate(self._att_axes)}
            self._att_last = {
                "q": q.detach().clone(), "pop": pop.detach().clone(),
                "ax_sc": {ax: sc.detach().clone() for ax, sc in ax_sc.items()},
                "ax_en": dict(ax_en), "w_ax": w_ax.copy(),
            }
            if y_nrm_rel <= 1e-9:
                empty["axis_weights"] = ax_w_dict
                return empty
        else:
            if mode == "causal":
                y, ax_w_dict = self._bond_read(self._ME_tot, q), {"causal": 1.0}
            elif mode == "content":
                y, ax_w_dict = self._bond_read(self._MA_tot, q), {"content": 1.0}
            elif mode == "causal2":
                y1 = self._bond_read(self._ME_tot, q)
                n1 = float(torch.linalg.vector_norm(y1))
                y = self._bond_read(self._ME_tot, y1 * (float(np.sqrt(self.n)) / n1)) if n1 > 1e-9 else zero_w
                ax_w_dict = {"causal2": 1.0}
            elif mode == "rule":
                y = self._rule_response(self._context_wave(cue_key) if cue_key else q) if self.MR is not None else zero_w
                ax_w_dict = {"rule": 1.0}
            elif mode == "positional":
                y, ax_w_dict = q * self._advance ** max(0, int(pos or 0)), {"positional": 1.0}
            else:
                y, ax_w_dict = self._bond_read(self._ME_tot + self._MA_tot, q), {"content": 0.5, "causal": 0.5}
            y_nrm = float(torch.linalg.vector_norm(y))
            if y_nrm <= 1e-9:
                empty["axis_weights"] = ax_w_dict
                return empty
            raw = (Z_pop.conj() @ (y * (float(np.sqrt(self.n)) / y_nrm))).real / self.n
            y_nrm_rel = y_nrm / float(np.sqrt(self.n))

        bg = float(raw.median()) if pop.numel() >= 3 else 0.0
        mad = float((raw - bg).abs().median()) * 1.4826 if pop.numel() >= 3 else 0.0
        bar = max(bg + max(mad, 0.0), sigma_n, float(abstain_threshold))
        w_raw = (raw - bar).clamp(min=0.0).pow(max(1.0, p_use))
        w_sum = float(w_raw.sum())
        if w_sum <= 1e-12:
            return {"wave": zero_w, "weights": [], "visibility": 0.0, "abstain": True,
                    "energy": round(y_nrm_rel, 4), "axis_weights": ax_w_dict,
                    "meta_plasticity": round(float(self._meta_plasticity), 3)}
        w_norm = w_raw / w_sum
        mix_wave = (w_norm.to(Z_pop.dtype)[:, None] * Z_pop).sum(dim=0)
        mw_n = float(torch.linalg.vector_norm(mix_wave))
        if mw_n > 1e-9:
            mix_wave = mix_wave * (float(np.sqrt(self.n)) / mw_n)
        nz = (w_norm > 1e-4).nonzero().flatten()
        top_w = torch.topk(w_norm[nz], min(int(top_k), int(nz.numel())))
        weights = [(self._key_at[int(pop[nz[int(i)]])], round(float(v), 4)) for v, i in zip(top_w.values, top_w.indices)]
        top_r = torch.topk(raw, min(2, int(pop.numel())))
        s1 = float(top_r.values[0])
        s2 = float(top_r.values[1]) if top_r.values.numel() > 1 else 0.0
        return {
            "wave": mix_wave, "weights": weights, "visibility": round(visibility(s1, s2), 4),
            "abstain": False, "energy": round(y_nrm_rel, 4),
            "axis_weights": ax_w_dict, "meta_plasticity": round(float(self._meta_plasticity), 3),
        }

    def attend_feedback(
        self,
        reward: float = 0.0,
        *,
        target_key: str | None = None,
        lr: float = 0.35,
        gate_lr: float = 0.25,
    ) -> dict:
        """5-й уровень обучения (без backprop): 3-факторная RPE-пластичность весов внимания + мета-пластичность.

        Геометрия `U` остаётся неприкосновенной; обучаются только 4 веса осей `_att_theta`, острота `_att_sharp`,
        волновой контекстный гейт `_att_gate (4, n)` и скорость пластичности `_meta_plasticity` от удивления `|RPE|`.
        """
        torch, _dev = torch_device()
        last = self._att_last
        if last is None:
            return {"updated": False, "rpe": 0.0, "axis_weights": {}, "meta_plasticity": round(float(self._meta_plasticity), 3)}
        axes, q, pop, ax_sc, w_ax = self._att_axes, last["q"], last["pop"], last["ax_sc"], last["w_ax"]
        axis_credit = np.zeros(len(axes), dtype=np.float32)
        if target_key is not None and target_key in self:
            r_t = self._r(target_key)
            loc = (pop == r_t).nonzero().flatten()
            if loc.numel() > 0:
                li = int(loc[0])
                for i, ax in enumerate(axes):
                    sc_v = ax_sc[ax]
                    med_a = float(sc_v.median()) if sc_v.numel() >= 3 else 0.0
                    axis_credit[i] = max(0.0, float(sc_v[li]) - med_a)
                best_hit = float(axis_credit.max()) if float(axis_credit.max()) > 1e-6 else 1.0
                r_eff = float(np.clip(2.0 * (float(np.dot(w_ax, axis_credit)) / best_hit) - 1.0, -1.0, 1.0)) if reward == 0.0 else float(reward)
            else:
                r_eff = float(reward)
        else:
            r_eff = float(reward)

        if float(axis_credit.max()) <= 1e-5 and reward == 0.0:
            return {"updated": False, "rpe": 0.0, "sharpness": round(self._att_sharp, 3),
                    "meta_plasticity": round(float(self._meta_plasticity), 3),
                    "axis_weights": {ax: round(float(w_ax[i]), 4) for i, ax in enumerate(axes)},
                    "updates": self._att_updates}

        rpe = float(r_eff - self._att_r_base)
        # Каждая дискретная проба стенда даёт одну экспозицию. Фон и
        # подвижность — краткие состояния, форма сохранённой волны от них не тает.
        step = -np.expm1(-MOMENT_S / TAU_S)
        self._att_r_base += step * rpe
        self._meta_plasticity += step * (1. + min(1.5, abs(rpe)) - self._meta_plasticity)
        active = np.array([last["ax_en"].get(ax, 0.) > 1e-6 for ax in axes])
        if float(axis_credit.max()) > 1e-5:
            delta = axis_credit / axis_credit.sum() - w_ax
        else:
            delta = rpe * (w_ax - (w_ax * active).sum() / max(1, active.sum()))
        delta = delta * active * self._meta_plasticity
        self._att_theta = np.clip(self._att_theta + lr * delta, -4., 4.).astype(np.float32)

        # Локальная поправка в направлении запроса. Ортогональные проекции
        # сохранены, а совпавшая составляющая насыщается по мере записи.
        gate = self._att_gate
        u = self._cue(q)
        along = (gate.conj() @ u).real / self.n
        impulse = torch.as_tensor(delta * gate_lr, device=q.device, dtype=along.dtype)
        change = (impulse - impulse.abs() * along) / (1. + impulse.abs())
        gate.add_(change[:, None] * u)
        self._att_sharp = float(np.clip(self._att_sharp + step * rpe, 1.5, 5.))
        self._att_updates += 1
        cur_w = self._attend_axis_weights(q, last["ax_en"])
        return {
            "updated": True, "rpe": round(rpe, 4), "sharpness": round(self._att_sharp, 3),
            "meta_plasticity": round(self._meta_plasticity, 3),
            "axis_weights": {ax: round(float(cur_w[i]), 4) for i, ax in enumerate(axes)},
            "updates": self._att_updates,
        }

    def attend_stats(self) -> dict:
        """Текущее состояние 5-го уровня обучения (веса осей внимания, острота и мета-пластичность)."""
        torch, _dev = torch_device()
        th = self._att_theta
        w = np.exp(th - float(th.max()))
        w = w / max(float(w.sum()), 1e-9)
        return {
            "global_axis_weights": {ax: round(float(w[i]), 4) for i, ax in enumerate(self._att_axes)},
            "sharpness": round(float(self._att_sharp), 3),
            "meta_plasticity": round(float(self._meta_plasticity), 3),
            "reward_baseline": round(float(self._att_r_base), 4),
            "updates": int(self._att_updates),
            "gate_norm": round(float(torch.linalg.vector_norm(self._att_gate)) / float(np.sqrt(self.n)), 4),
        }


    def _context_wave(self, key: str):
        """Дистрибутивный контекстный отпечаток сборки в 10D кристалле: какие слова с ней со-встречаются
        в `MA + ME`, в центрированном словесном базисе `Z - _axes()` (без чанков, сердца и общего фона голоса).
        Две сборки из одного функционального класса (напр. «волк» и «рысь») имеют резонирующие контекстные волны
        как на синтетических фазах, так и на живой речи Piper."""
        torch, dev = torch_device()
        if key not in self:
            return torch.zeros(self.n, dtype=torch.complex64, device=dev)
        r = self._r(key)
        # Use the same background at the emitter and the receiver. Once hop
        # keeps only phase, a common voice can no longer be subtracted there.
        axes = self._axes()
        z = self.Z[r] - axes[r]
        y = self._bond_read(self._MA_tot + self._ME_tot, z)
        y_nrm = float(torch.linalg.vector_norm(y))
        if y_nrm <= 1e-6:
            return z
        m = self._m
        pop = (self.live[:m] & (self.area[:m] == WORD)).nonzero().flatten()
        pop = pop[pop != r]
        if pop.numel() > 0:
            Zc = self.Z[pop] - axes[pop]
            sc = (Zc.conj() @ y).real / self.n
            med = float(sc.median()) if sc.numel() >= 3 else 0.0
            mad = float((sc - med).abs().median()) * 1.4826 if sc.numel() >= 3 else 0.0
            bar = max(med + 1.5 * mad, TWO_SIGMA / float(np.sqrt(2.0 * self.n)))
            w = (sc - bar).clamp_min(0.0)
            return w.to(self.Z.dtype) @ Zc
        return torch.zeros(self.n, dtype=torch.complex64, device=dev)

    def _rule_response(self, context):
        """A near-zero contextual current stays weak even at a familiar phase."""
        return self._read_hop(self.MR, self._lat.gather(context))

    def bind_rule(self, premise_keys: list[str], conclusion_key: str, weight: float = 1.0) -> None:
        """2-й кортикальный этаж (`MR`): записывает абстрактное правило `контекстный класс(premise) → conclusion`.
        Ключом в `MR` служит дистрибутивная контекстная волна `ctx(x)` из `MA + ME`: новое слово из того же
        контекстного класса автоматически наследует правило без общих звуков."""
        if conclusion_key not in self:
            return
        torch, _dev = torch_device()
        z_dst = self.Z[self._r(conclusion_key)] * float(weight)
        for pk in premise_keys:
            if pk not in self:
                continue
            c_wave = self._context_wave(pk)
            if float(torch.linalg.vector_norm(c_wave)) > 1e-6:
                current = timewaves.bond_current(self._lat.gather(c_wave), z_dst, self._lat.nbr)
                self.MR = current if self.MR is None else self.MR.add_(current)

    def infer_rule(self, cue_key: str, area: int = WORD, top_k: int = 5) -> list[tuple[str, float]]:
        """Применяет абстрактные правила 2-го этажа `MR` к слову `cue_key`: `ctx(cue) → MR → следствия`."""
        if self.MR is None or cue_key not in self:
            return []
        torch, _dev = torch_device()
        c_wave = self._context_wave(cue_key)
        if float(torch.linalg.vector_norm(c_wave)) <= 1e-6:
            return []
        y = self._rule_response(c_wave)
        m = self._m
        pop = (self.live[:m] & (self.area[:m] == int(area))).nonzero().flatten()
        if pop.numel() == 0:
            return []
        rows, w = self._decode_wave(y, pop, floor_min=0.05)
        if rows.numel() == 0:
            # A rejected weak response must not be normalised to unit power
            # and reinterpreted as a new, high-confidence observation.
            return []
        order = torch.argsort(w, descending=True)[:int(top_k)]
        return [(self._key_at[int(rows[i])], float(w[i])) for i in order.tolist()]

    def infer_rule_confident(self, cue_key: str, area: int = WORD, threshold: float = 0.5, top_k: int = 5) -> dict:
        """`infer_rule` с отказом по видности `(s1 - s2) / s1` (visibility-based abstain, без температуры)."""
        from house.laws import visibility
        top = self.infer_rule(cue_key, area=area, top_k=max(2, int(top_k)))
        if not top:
            return {"answer": None, "confidence": 0.0, "abstain": True, "top": []}
        s1 = float(top[0][1])
        s2 = float(top[1][1]) if len(top) > 1 else 0.0
        vis = visibility(s1, s2)
        abstain = vis < float(threshold)
        return {
            "answer": None if abstain else top[0][0],
            "confidence": round(vis, 4),
            "abstain": abstain,
            "top": top[:int(top_k)],
        }

    def set_goal(self, goal_key: "str | None") -> bool:
        """Цель удерживает фазу даже при переиспользовании строки."""
        self.H_goal = self.Z[self._r(goal_key)].clone() if goal_key in self else None
        return self.H_goal is not None

    def clear_goal(self) -> None:
        self.H_goal = None

    def _passage(self, wave, basis):
        """Мощность проекции в единицах активности поля."""
        power = self._projection(self._cue(wave), basis).square()
        return power * (power >= self.x_min)

    def _backward(self, target, rows):
        """Сопряжённое чтение возвращает причины в координатах hop (в центрированном базисе без фона голоса)."""
        torch, _ = torch_device()
        self._axes()
        Zc = self._zc_buf
        y = self._bond_read_back(self._ME_tot, target)
        # Ограничиваем временный тензор (пакет × n × k), не число кандидатов.
        return torch.cat([self._passage(y, self._lat.hop(Zc[r])) for r in rows.split(16)])

    def _return_path(self, start, end, limit, area):
        """От цели назад по ME. Вперёд проходят только встречные отклики."""
        torch, _ = torch_device()
        self._axes()
        Zc = self._zc_buf
        pop = (self.live[:self._m] & (self.area[:self._m] == area)).nonzero().flatten()
        origin = pop == start
        reached = pop == end
        if not origin.any() or not reached.any():
            return []

        def meeting(z, active, power):
            forward = self._bond_read(self._ME_tot, z)
            return self._passage(forward, Zc[active]) * power

        front = reached.float()
        fronts = []
        while not reached[origin].item():
            if len(fronts) >= limit:
                return []
            rows = front.nonzero().flatten()
            active, power = pop[rows], front[rows]
            fronts.append((active, power))
            source = power.to(self.Z.dtype) @ Zc[active]
            front = self._backward(source, pop).masked_fill(reached, 0)
            # Встречный ток — произведение амплитуд в обоих направлениях.
            # Обратное чтение уже нормирует источник. Прямую мощность
            # усредняем по долям того же фронта. Одностороннее эхо ME†
            # не расходует первый приход.
            incoming = front.nonzero().flatten()
            if incoming.numel():
                share = power / power.sum()
                replies = torch.stack([meeting(z, active, share).sum() for z in self.Z[pop[incoming]]])
                front[incoming] = (front[incoming] * replies).sqrt()
            if not front.any():
                return []
            reached |= front > 0  # каждый участок излучает только при первом приходе

        path = []
        for active, power in reversed(fronts):
            both = meeting(self.Z[start], active, power)
            start = int(active[both.argmax()])
            path.append((start, both))
        return path

    def bridge(self, key_a: str, key_b: str, area: int = WORD, top_k: int = 5, directed: bool = True) -> list:
        """Промежуточные сборки пути или общий отклик двух подсказок."""
        if key_a not in self or key_b not in self or top_k <= 0:
            return []
        a, b = self._r(key_a), self._r(key_b)
        if directed:
            path = self._return_path(a, b, self._m, area)
            hits = [(self._key_at[r], float(w.max().sqrt())) for r, w in path[:-1]]
        else:
            pop = (self.live[:self._m] & (self.area[:self._m] == area)).nonzero().flatten()
            pop = pop[(pop != a) & (pop != b)]
            def response(r):
                wave = self._bond_read(self._MA_tot + self._ME_tot, self.Z[r])
                return self._passage(wave, self.Z[pop])
            both = (response(a) * response(b)).sqrt()
            hits = [(self._key_at[int(pop[i])], float(both[i])) for i in both.nonzero().flatten()]
        return sorted(hits, key=lambda pair: -pair[1])[:top_k]

    def goal_plan(self, start_key: str, goal_key: str, max_hops: int = 8, area: int = WORD) -> dict:
        """Последовательность событий в ME. Правила о свойствах читаются отдельно через infer_rule."""
        from house.laws import visibility
        path, strength = [], 1.
        self.clear_goal()
        if start_key in self and self.set_goal(goal_key):
            path.append(start_key)
            for row, both in self._return_path(self._r(start_key), self._r(goal_key), max_hops, area):
                path.append(self._key_at[row])
                strength = min(strength, visibility(*both.topk(min(2, both.numel())).values.tolist()))
        reached = bool(path and path[-1] == goal_key)
        if reached:
            self.clear_goal()
        return dict(path=path, reached=reached, min_visibility=strength if len(path) > 1 else 0.,
                    goal_held_during=bool(path), goal_cleared=self.H_goal is None)

    # ── Универсальная адаптивная моторика прямо в 10D кристалле `MM` (любое число конечностей/суставов!) ──
    # Каждый моторный канал `<name>` имеет в кристалле пару ортогональных полярных фаз `мотор:<name>+` / `мотор:<name>-`
    # (агонист / антагонист — сгибатель / разгибатель). Никакого жёсткого списка конечностей: мир может подключать,
    # добавлять или отключать любое число каналов. MM живёт на той же лестнице, что ME, MA и MK.

    def _motor_port(self, channel: str):
        """Детерминированная пара полярных 10D фаз (агонист, антагонист) для произвольного моторного канала."""
        key_p, key_m = f"мотор:{channel}+", f"мотор:{channel}-"
        for k in (key_p, key_m):
            if k not in self._rp_cache:
                import hashlib
                torch, dev = torch_device()
                h64 = int.from_bytes(hashlib.blake2b(k.encode("utf-8"), digest_size=8).digest(), "little")
                gen = torch.Generator(device=dev).manual_seed((self._seed * 1315423911 ^ h64) & 0x7FFFFFFFFFFFFFFF)
                self._rp_cache[k] = torch.exp(1j * TWO_PI * torch.rand(self.n, generator=gen, device=dev)).to(torch.complex64)
        return self._rp_cache[key_p], self._rp_cache[key_m]

    def _pairs(self, channels):
        torch, _ = torch_device()
        return torch.stack([torch.stack(self._motor_port(str(ch))) for ch in channels]).unbind(1)

    def _poles(self, channels):
        a, b = self._pairs(channels)
        return a - b

    def motor_read(self, channels, cue=None):
        """Тяга MM от поля без пробы, подкрепления и записи следа действия."""
        if self.MM is None or not channels:
            return {str(ch): 0. for ch in channels}
        y = self._bond_read(self._MM_tot, self._cue(self.H if cue is None else cue))
        scale = 2.5 / (self.n * max(1., float(y.norm()) * self.x_min))
        pulls = ((self._poles(channels).conj() @ y).real * scale).tanh()
        return dict(zip(map(str, channels), pulls.tolist()))

    def sensory_front(self):
        """Последний измеренный фронт в координатах связей. Тишина тоже наблюдаема."""
        if self._front is None:
            return self.H.new_zeros(self.n)
        return self._front.source

    def motor_stroke(self, drive, tick):
        """Интеграл копии за окно относительно его центра. Перестановка
        противоположных импульсов меняет квадратуру при нулевом среднем."""
        omega, count = self._lat.omega, len(drive)
        _, area = timewaves.exposure(omega, tick)
        times = (np.arange(count-1, -1, -1) - count / 2) * tick
        return area / MOMENT_S * (timewaves.phase(omega, times) @ drive)

    def motor_source(self, channels, stroke, *, change=None):
        """Разность полюсов переносит ход. Сумма переносит изменение скорости.
        Обе моды одной пары пишутся и читаются на одних и тех же связях MM.
        Установившийся привод возбуждает только разностную моду.
        """
        pos, neg = self._pairs(channels)
        m = pos.new_tensor(stroke) @ (pos - neg)
        if change is not None:
            m = m + pos.new_tensor(change) @ (pos + neg)
        return m / np.sqrt(2.)

    def motor_echo(self, channels, stroke, *, change=None):
        """Открытое измерение самой MM. Не сдвигает время и волны в пути."""
        m = self.motor_source(channels, stroke, change=change)
        prediction = m * 0 if self.MM is None else self._bond_read_back(self._MM_tot, m)
        return m, prediction

    def optical_modes(self):
        """Оптическая часть последнего измерения в базисе связей."""
        return () if self._front is None else tuple(self._front.modes[self._optical_range])

    def _motion_front(self, previous_light):
        """В паузе камеры тело продолжает измерения. Свет прошлого кадра
        нужен только для сравнения снимков. В MA и ME он не повторяется."""
        if previous_light is None:
            return None if self._front is None else (self._front.source, self._front.modes, self._optical_range)
        modes = [] if self._front is None else list(self._front.modes)
        eye = slice(0, 0) if self._front is None else self._optical_range
        modes[eye] = previous_light
        return (sum(modes), modes, slice(eye.start, eye.start + len(previous_light))) if modes else None

    def motion_forecast(self, motor, start, end, *, previous_light=None):
        """Прогноз от прежнего фронта без изменения памяти и времени."""
        before = self._motion_front(previous_light)
        history = self._outward
        source = None
        zero = self.H.new_zeros(self.n)
        if motor is not None or history is not None:
            port = ScatteringPort(self._lat, zero if before is None else before[0])
            # The sampled opening is already weighted when it occupies
            # only part of the last measured grain. Each completed grain
            # transmits once, including those after the drive has stopped.
            grains = grain_of(end) - grain_of(start)
            total = zero
            for _ in range(grains):
                output, history = port.step(zero if motor is None else motor, history)
                total = total + output
            if grains:
                source = total / grains
        prediction = zero if source is None or self.MM is None else self._bond_read_back(self._MM_tot, source)
        return prediction, source, history

    def open_motion(self, motor, start, end, *, previous_light=None):
        """Запись MM и смена истории ждут конца измерения."""
        prediction, source, history = self.motion_forecast(motor, start, end, previous_light=previous_light)
        self.expect_motion(prediction, previous_light=previous_light)
        self._travelling = source, history

    def expect_motion(self, prediction, *, previous_light=None):
        before = self._motion_front(previous_light)
        self._travelling = None
        self._efference = before, prediction
        # The next prediction does not end the last measured current.
        # Only a completed comparison can replace that physical sample.
        self._motion_unmet = None

    def settle_motion(self, motor, dt, *, optical_change=None):
        """Встреча на границе экспозиции. Измерение и прогноз одного сдвига
        складываются в базисе hop. Тишина оставляет невыполненный прогноз.
        """
        if self._efference is None:
            return None
        before, expected = self._efference
        self._efference = None
        source = motor
        if self._travelling is not None:
            source, self._outward = self._travelling
            self._travelling = None
        self._motion_current = self._motion_load = None
        modes = list(self._front.modes) if self._front is not None else []
        previous = list(before[1]) if before is not None else []
        optical = None
        if optical_change is not None:
            # Only the eye knows which cells had both samples. Replace the
            # two absolute images by their measured changes exactly once.
            if self._front is not None:
                del modes[self._optical_range]
            if before is not None:
                del previous[before[2]]
            changes = list(self.optical_changes(*optical_change))
            optical = sum(changes, self.H.new_zeros(self.n))
            modes.extend(changes)
        modes.extend(-u for u in previous)
        if optical is None:
            observed = self.sensory_front()
            if before is not None:
                observed = observed - before[0]
        else:
            torch, _ = torch_device()
            observed = torch.stack(modes).sum(0) if modes else optical
        self._matched = None
        result = None
        if expected is not None:
            self._matched = self._resonance(expected, modes, observed)
            result = MotionReturn(observed, expected, self._matched, optical)
            self._motion_unmet = result.unmet
        # Обратный ток по тем же рёбрам ДО их записи. Своя только что
        # выписанная связь не может служить свидетельством увиденного.
        if self.MM is not None:
            if before is not None and self._front is not None:
                residual = observed if result is None else result.residual
                flow = self._read_hop(self._MM_tot, residual)
                # В полюсах отделяем уже ушедший импульс. В его направлении
                # остаётся нагрузка, независимая волна может возбудить привод.
                load = 0. if motor is None else self._cancelled(flow, motor)
                free = flow - load
                self._motion_current = self._passive_current(free, residual.norm().square())
                if motor is not None:
                    self._motion_load = load * self.x_min
            elif result is not None:
                # Без двух измерений нельзя отличить движение от уровня.
                # Только совпадение с копией импульса нагружает его моду.
                self._motion_load = self._read_hop(self._MM_tot, result.cancelled) * self.x_min
        if source is not None and result is not None:
            self.motor_return(source, result.error, dt)
        return result

    def return_front(self):
        """Исходный уровень плюс необъяснённый ход. Рецепторы остаются сырыми."""
        front = self.sensory_front()
        return front if self._matched is None else front - self._matched

    def release_motion(self):
        self._efference = self._matched = self._motion_current = self._motion_unmet = self._motion_load = None
        self._outward = self._inward = self._travelling = self._held_copy = None
        self._motor_front = self._motor_flux = None
        self._strain = self._recoil = None

    def _passive_current(self, response, incident):
        """Мощность поля на узел, у привода на принятую моду. Ограничение
        обоими источниками 1/P = 1/P_отклика + 1/P_входа."""
        power = response.norm().square()
        # Compare both powers in site units, then convert to a mode once.
        transfer = cancellation_gain(incident, incident + power)
        return response * (transfer / self.n).sqrt()

    def motor_return(self, m, error, dt):
        """Ошибка Δu − MM†m действует на те же рёбра. Подвижность ограничена
        мощностью, пришедшей к каждому узлу по его собственным связям."""
        nbr = self._lat.nbr
        load = self._scatter_bonds(m.abs().square()[:, None].expand_as(nbr)) / self._lat.k
        self._motor_deposit(timewaves.bond_current(error / (TAU_S / dt + load), m, nbr))

    def motor_current(self, rest, *, elastic=True):
        """Поле и обратный ток MM встречаются на одном сопротивлении."""
        return self._motor_incident(rest, elastic)[0]

    def _motor_recall(self, wave):
        """Взаимный перенос в обмотку. Сохраняем местную амплитуду обеих
        квадратур, чтобы MM(P−A) совпадало с MM(P)−MM(A) до нагрузки."""
        return self._read_hop(self._MM_tot, self._lat.gather(wave)) * self.x_min

    @staticmethod
    def _motor_shunt(wave, load, reference):
        """Вдоль нагрузки остаётся доля P₀/(P₀+‖L‖²) тока любого знака."""
        return wave - load * ((load.conj() @ wave).real / (reference + load.norm().square()))

    def _motor_resonance(self, current, expected, reference):
        """Возврат потерь обмотки через дошедшую моду MM(P−A).

        В единицах привода q = expected / √(P₀ + ‖expected‖²).
        Приём q† и отдача q взаимны. За оборот вдоль q сохраняется
        доля ‖q‖² амплитуды прошлого фронта. Поперечные и встречные
        волны потерь не возмещают. При нулевом суммарном притоке
        обмотка получает ровно r = q Re⟨q,w⟩₊. При встречном токе
        интерференция происходит до насыщения.
        """
        power = expected.norm().square()
        mode = expected * (reference + power).rsqrt()
        share = (mode.conj() @ self._motor_front).real.clamp(0., 1.)
        # Возвращённая мощность уже в токе. Оставшаяся потеря
        # P₀(1−‖r‖²) без вычитания близких единиц на сильном резонансе.
        loss = reference * (reference + (1. - share.square()) * power) / (reference + power)
        return current + mode * (reference**.5 * share), loss

    def _motor_incident(self, rest, elastic):
        # Поток через обмотку за зерно. Норма столбца Y равна норме
        # строки (Y эрмитова). Свободный ток наводит изменение потока.
        # Постоянное поле не создаёт постоянной тяги случайной полярности.
        # Через выученные рёбра поле и ожидание могут действовать и в покое.
        field = self.H * (GRAIN_S * self._lat.local_rate(area=self.medium.area))
        current = (field if self._motor_flux is None else field - self._motor_flux) * self.x_min
        history = self._inward
        # На свободных полюсах единица — мощность поля. У подключённого
        # тела это мощность переноса при единичном поле на исходной решётке.
        binding = self._motor_coupling
        reference = 1. if binding is None else binding.reference_power
        if self.MM is not None:
            response = self._motor_recall(field)
            if rest is None:
                expected = self.H.new_zeros(self.n)
            else:
                # Единая точка чтения ожидания: событийный остаток `rest = P − A`
                # и совершаемая вдоль него работа живого геометрического склона `_imprint_tot`.
                # Проекция `max(0, Re⟨r̂, live⟩) · r̂` не может сменить знак уже выбранного
                # ожидания при конкуренции и мгновенно гаснет при подтверждении (`rest → 0`).
                tension = rest
                if self._front is not None and self._front.diffracted is not None:
                    r_norm = rest.norm()
                    if float(r_norm) > 1e-12:
                        live = self._front.diffracted
                        if self._absorbed is not None:
                            live = live - self._cancelled(self._absorbed, live)
                        r_hat = rest / r_norm
                        tension = rest + r_hat * (r_hat.conj() @ live).real.clamp_min(0.)
                expected = self._motor_recall(tension)
            if self._absorbed is not None:
                # Ортогональные ощущения могут вести на одну обмотку.
                # Нагрузку от подтверждения видят оба тока MM на выходе
                # связей. Новое измерение и механическая отдача независимы.
                load = self._motor_recall(self._absorbed)
                response = self._motor_shunt(response, load, reference)
                expected = self._motor_shunt(expected, load, reference)
            if self._motion_current is not None:
                response = response + self._motion_current
            if elastic and self._recoil is not None:
                response = response + self._recoil
            if binding is not None:
                # Одинаковый порт и одинаковые задержки. Разделяем слагаемые
                # до встречи, чтобы фон и отдача не подпитывали сами себя.
                torch, _ = torch_device()
                port = ScatteringPort(self._lat, self.sensory_front())
                received, history = port.step(torch.stack((response, expected)), history, adjoint=True)
                response, expected = received
            current = current + response + expected
            if self._motor_front is not None:
                current, reference = self._motor_resonance(current, expected, reference)
        return current / (reference + current.norm().square()).sqrt(), history, field

    def motor_response(self, initial, drive, dt):
        """Точный ход w' = a(d−w) − L⟨L,w⟩/T при постоянном токе и нагрузке.

        L = отклик MM / √n, так что ‖L‖² — средняя мощность по узлам.
        Вклад нагрузки в d‖w‖²/dt
        равен −2|⟨L,w⟩|²/T. Поперечные моды сохраняют свободный ход.
        """
        # Passive winding. The driving field itself supplies all rotation.
        a = 1 / MOMENT_S
        free = drive + (initial - drive) * np.exp(-a * dt)
        load = self._motion_load
        if load is None:
            return free
        power = load.abs().square().sum()
        rate = a + power / MOMENT_S
        equilibrium = drive * (a / rate)
        damped = equilibrium + (initial - equilibrium) * (-rate * dt).exp()
        return free + load * ((load.conj() @ (damped - free)) / power.clamp_min(1e-30))

    def motor_advance(self, drive, dt):
        self._motor_wave = self.motor_response(self._motor_wave, drive, dt)

    @contextmanager
    def motor_interval(self, start, end, *, held=None):
        """Couple the physical winding while the house lives this interval.

        Split at completed field fronts. At either end a camera boundary
        may bisect a grain. The old field drives up to the change, never
        the field that will only become available after that change.
        """
        if self._motor_at is not None or end < start:
            raise ValueError("Overlapping or reversed motor interval")
        self._motor_at, self._held_copy = start, held
        try:
            yield
            self._drive_until(end)
        finally:
            self._motor_at = self._held_copy = None

    def _drive_until(self, t):
        dt = t - self._motor_at
        if dt > 0:
            drive, history, field = self._motor_incident(self.expectation(), True)
            self.motor_advance(drive, dt)
            if grain_of(t) > grain_of(self._motor_at):
                # motor_advance заменяет тензор. Чтения и доли того же
                # зерна не успевают замкнуть ещё один оборот.
                self._motor_front = self._motor_wave
                self._motor_flux = field
                self._inward = history
                # The old opening still acts until the next command arrives.
                # Its leading edge was already transmitted.
                if self._travelling is None and (self._outward is not None or self._held_copy is not None):
                    port = ScatteringPort(self._lat, self.sensory_front())
                    held = self._held_copy if self._held_copy is not None else self.H.new_zeros(self.n)
                    _, self._outward = port.step(held, self._outward)
            self._motor_at = t

    def couple_motor(self, channels, hold, slope):
        """Сопряжение текущего открытия с копией на том же интервале.

        Предыдущее открытие уже состоялось. Его вариация равна нулю.
        Геометрия обмоток принадлежит подключённому телу, не снимку памяти.
        """
        pos, neg = self._pairs(channels)
        poles = pos - neg
        # J maps a change of opening to a copy on n sites. Work is
        # Re <J dq, u> / n. The winding already carries u / sqrt(n),
        # so its conjugate terminal is J / sqrt(n).
        derivative = (poles * hold + (pos + neg) * slope) / np.sqrt(2. * self.n)
        # Масштаб свободной обмотки определяется при подключении. Ни текущая
        # сцена, ни накопленная деформация не перенормируют полученный ток.
        reference = (GRAIN_S * self._lat.local_rate()).square().mean()
        self._motor_coupling = MotorCoupling(tuple(channels), derivative, reference)

    def motor_output(self, channels, wave):
        """Выход привода на полюсах каналов. Инерция и пределы момента живут в теле мира."""
        binding = self._motor_coupling
        ports = binding.winding if binding is not None and binding.channels == tuple(channels) else self._poles(channels)
        return (ports.conj() @ wave).real.tanh()

    def motor_flow(self, channels, dt=None):
        """Read the output. Only isolated probes hold the field fixed for dt."""
        if dt is not None:
            self.motor_advance(self.motor_current(self.expectation()), dt)
        return self.motor_output(channels, self._motor_wave).tolist()

    def _motor_deposit(self, current):
        if self.MM is None:
            self.MM, self._MM_tot = self._new_trace()
        self._deposit(self.MM[0], self._MM_tot, current)

    def motor_step(self, channels, cue=None, reward=0., explore=.25, *, elapsed_s=MOMENT_S):
        """Дискретный стенд с внешней обратной связью. В комнате действует взаимное чтение MM."""
        if not np.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("elapsed_s must be finite and nonnegative")
        r = float(np.clip(reward, -1., 1.))
        if r:
            trace, self._EM = self._EM, None
            if trace is not None:
                # Обновляется только проекция на оставшийся след пробы.
                power = trace.abs().square().mean()
                match = 0. if self.MM is None else (trace.conj() * self._MM_tot).real.mean()
                self._motor_deposit(trace * ((r - abs(r) * match) / (1 + abs(r) * power)))
            return {str(ch): 0. for ch in channels}

        src = self.H if cue is None else self._cue(cue)
        pulls = self.motor_read(channels, src)
        keep = float(np.exp(-elapsed_s / MOMENT_S))
        if self._EM is not None:
            self._EM.mul_(keep)
        if keep == 1 or not bool(src.any()):
            return pulls
        wave = src.new_zeros(src.shape)
        for ch, base in pulls.items():
            pos, neg = self._motor_port(ch)
            noise = self._motor_rng.normal(0., explore) if explore else 0.
            pulls[ch] = float(np.clip(base + noise, -1., 1.))
            wave.add_(pos - neg, alpha=pulls[ch])
        self._EM = self._bond_write(self._EM, src, wave * (1 - keep))
        return pulls

    @staticmethod
    def _mix(weights, layers):
        """Один перенос между уровнями для обеих компонент комплексного поля."""
        torch, _ = torch_device()
        return torch.view_as_complex(torch.tensordot(weights, torch.view_as_real(layers), dims=([-1], [0])))

    def _water(self, layers):
        return self._mix(self._capacity, layers)

    def _refresh(self, transfer=None):
        for layers, total in ((self._sensory, self._sensory_tot), (self.MK, self._MK_tot), (self.MM, self._MM_tot)):
            if layers is not None:
                if transfer is not None:
                    layers.copy_(self._mix(transfer, layers))
                total.copy_(self._water(layers))
        self._mk_active = bool((self._MK_tot.abs() > 0).any())
        self._deep = None

    def _consolidate_imprint(self, slept: float) -> None:
        """Ночной перенос равновесия `_imprint` по той же лестнице Бенна–Фузи, что MA/ME/MK/MM."""
        if self._imprint is None or self._imprint_ladder is None or slept <= 0.0:
            return
        self._imprint_ladder[0].copy_(self._imprint[0])
        self._imprint_ladder.copy_(self._mix(self._ladder(slept), self._imprint_ladder))
        self._imprint_tot.copy_(self._water(self._imprint_ladder))
        self._imprint[0].copy_(self._imprint_ladder[0])

    # ── L1 волна ──
    def _z(self, phases):
        torch, dev = torch_device()
        return torch.as_tensor(np.exp(1j * (np.asarray(phases, dtype=float)[: self.n] % TWO_PI)), dtype=torch.complex64,
                               device=dev)

    def prepare(self, size: int, *, spatial=False, grid=None):
        """Проекция входа ширины `size` → `n` фаз по сиду среды.
        Горячие покадровые проекторы (`size <= 512`) лежат на GPU; редкие крупные
        (раскладка места `3640` = 477 МБ) остаются в ОЗУ хоста, не занимая VRAM."""
        key = (self.n, self._seed, int(size), spatial, grid)
        if key not in _R:
            # A fixed angular address and a retinal velocity have independent
            # afferents even if the two grids happen to have equal dimensions.
            seed = self._seed + 1
            rng = np.random.default_rng([seed, 1] if spatial else seed)
            shape = (self.n, int(size))
            if grid is None:
                R = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
            else:
                R = timewaves.aperture(rng, self.n, grid)
            torch, dev = torch_device()
            _R[key] = torch.as_tensor(R, device=dev) if (dev.type == "cuda" and (int(size) <= 512 or spatial)) else R
        return _R[key]

    def project(self, e) -> np.ndarray:
        e = e.reshape(1, -1) if hasattr(e, "numel") else np.asarray(e, dtype=np.float32).reshape(1, -1)
        return self.project_rows(e)[0].cpu().numpy().astype(float)

    def project_rows(self, E):
        torch, _dev = torch_device()
        E = torch.as_tensor(E).float()
        E = E / torch.linalg.vector_norm(E, dim=1, keepdim=True).clamp_min(1e-9)
        R = self.prepare(E.shape[1])
        R = torch.as_tensor(R, device=E.device) if isinstance(R, np.ndarray) else R
        return torch.remainder(torch.angle(E.to(R.device).to(R.dtype) @ R.T), TWO_PI)

    def _cue(self, cue):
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
        if self._ax is None:
            torch, _dev = torch_device()
            m = self._m
            if self._ax_buf is None or self._ax_buf.shape != self.Z.shape:
                self._ax_buf = torch.zeros_like(self.Z)
            else:
                self._ax_buf.zero_()
            ax = self._ax_buf
            if m > 0:
                groups, inv = torch.unique(torch.stack([self.area[:m], self.lvl[:m].round().long()], 1),
                                           dim=0, return_inverse=True)
                live = self.live[:m].to(self.x.dtype)
                self._groups = len(groups), inv
                N = live.new_zeros(len(groups)).index_add_(0, inv, live).clamp_min(1.0)
                mu = torch.zeros((N.shape[0], self.n), dtype=self.Z.dtype, device=live.device).index_add_(
                    0, inv, self.Z[:m] * live[:, None].to(self.Z.dtype)) / N[:, None]
                ax[:m] = (mu * stein(self.n / N, mu.abs().pow(2).sum(1).clamp_min(1e-12))[:, None])[inv] * live[:, None]
            self._ax = ax
            if self._zc_buf is None or self._zc_buf.shape != self.Z.shape:
                self._zc_buf = torch.zeros_like(self.Z)
            if m > 0:
                torch.sub(self.Z[:m], ax[:m], out=self._zc_buf[:m])
                self._zc_buf[:m].mul_(self.live[:m].to(self.Z.dtype)[:, None])
            self._Zc = self._zc_buf[:m]
            if m:
                # На каждом контакте читаем той же апертурой, что и пишем.
                sites = self.medium.sites
                local = self.medium.project(self._Zc)
                if self.medium.basis is None:
                    local = local * np.sqrt(sites.shape[1] / self.n)
                if self._skin_rows:
                    # Skin rows already carry the actual terminal and its
                    # difference modes. Do not project them a second time.
                    unwired = torch.ones(m, dtype=torch.bool, device=self.Z.device)
                    unwired[list(self._skin_rows)] = False
                    rows = unwired.nonzero().flatten()
                    self._Zc[rows[:, None, None], sites] = local[rows, None]
                else:
                    self._Zc[:, sites] = local[:, None]
        return self._ax

    def _context(self, rows):
        """Контекст места строк `rows` (L2, L3) — читается прямо из кристалла `MK` против следа клеток места сейчас."""
        torch, dev = torch_device()
        m = self._m
        r_idx = torch.arange(m, device=dev) if isinstance(rows, slice) else rows
        if m == 0 or r_idx.numel() == 0:
            return torch.ones(r_idx.numel(), dtype=torch.float32, device=dev)
        # В _context(rows): пишем/читаем по _row_phase, нормируя на max_w (сохранённую воду без перекоса от 2+ мест)!
        # Когда тело переходит из места P1 в P2, в trace ещё 1-2 с остаётся хвост P1 — берём вектор с нормой |w_pl|=√n
        # и считаем косинусное сходство cos(m_i, near) — в точности как в L2/L3 (Howard & Kahana 2002)!
        near = self.trace[:m] * (self.live[:m] & (self.area[:m] == PLACE)).to(self.trace.dtype)
        if not bool((near > 0.0).any()):
            return torch.ones(r_idx.numel(), dtype=torch.float32, device=dev)
        # Нормируем near по L2 (чтобы сумма весов квадратов = 1, как в cos(m_i, near)):
        near_n = near / torch.linalg.vector_norm(near).clamp_min(1e-12)
        w_pl = (near_n.to(self.Z.dtype)[:, None] * self.Z[:m]).sum(dim=0)
        y = self._bond_read(self._MK_tot, w_pl)
        has_p = self.place_wt[r_idx] > 0.0
        is_pl = self.area[r_idx] == PLACE
        out = torch.ones(r_idx.numel(), dtype=torch.float32, device=dev)
        need = (has_p & ~is_pl).nonzero().flatten()
        if need.numel() > 0:
            r_need = r_idx[need]
            P_mat = torch.stack([self._row_phase(int(r)) for r in r_need.tolist()], dim=0)
            sc = ((P_mat.conj() @ y).real / self.n).clamp(min=0.0)
            # Если вещь бывала в нескольких местах, её L2-норма ≤ place_wt; нормируем по place_wt (cos ≤ 1)
            c = (sc / self.place_wt[r_need].clamp_min(1e-6)).clamp(0.0, 1.0)
            out[need] = c
        return out

    def _compete(self, z, drive, lam, steps, u=None, feedback=0., limit=1., tol=0.):
        """Сумма поля без собственного вклада. Противофаза гасит общий отклик до отсечки."""
        torch, _ = torch_device()
        u = torch.zeros_like(drive) if u is None else u
        a = torch.where(u > lam, u.clamp_max(limit), 0.)
        if len(z) > 1:
            basis = torch.view_as_real(z).flatten(1)
            power = basis.square().sum(1)
        for _ in range(steps):
            other = 0.
            if len(z) > 1:
                wave = a @ basis
                other = (basis @ wave - a * power).clamp_min(0) / self.n
            du = .25 * (drive + feedback * a - other - u)
            u = u + du
            active = torch.where(u > lam, u.clamp_max(limit), 0.)
            if tol and torch.maximum(du.abs(), (active - a).abs()).max() < tol:
                return u, active
            a = active
        return u, a

    def _mk_feedback(self, rows, cue):
        """Fraction of a mode returned by its context, never a fresh drive.

        hop reads phase even for a very small cue. Its response therefore
        sets a conductance. Only the actual mode amplitude can supply current.
        """
        response = self._bond_read(self._MK_tot, cue)
        gain = ((self.Z[rows].conj() @ response).real / self.n).clamp_min(0.)
        return self._context(rows) * (gain / (1. + gain))

    def _settle(self, rows, c, floor_bar: float = 0.0):
        """Подсказка `c` звучит популяции `rows` из покоя до неподвижной точки аттрактора (L3 / surfaced)."""
        torch, _dev = torch_device()
        if rows.numel() == 0:
            z = torch.zeros(0, dtype=torch.float32, device=c.device)
            return rows, z, z, z
        Zc = self.Z[rows] - self._axes()[rows]
        b = (Zc.conj() @ c).real / self.n
        lam = max(TWO_SIGMA / float(np.sqrt(2.0 * self.n)), self.x_min, float(floor_bar))
        on = b > lam
        rows, Zc, b = rows[on], Zc[on], b[on]
        if rows.numel() == 0:
            return rows, b, b, b
        ka_base = self._mk_feedback(rows, c) if self._mk_active else torch.zeros_like(b)
        steps = int(round(TAU_S / GRAIN_S)) * _M_STEPS
        # Запрос из покоя требует проверки сходимости. Передаём только прошедшие
        # порог фазы один раз, не синхронизируем устройство на каждой итерации.
        u, a = self._compete(Zc.cpu(), b.cpu(), lam, steps, feedback=ka_base.cpu(),
                             tol=self.x_min * GRAIN_S * .25)
        return rows, b, u.to(b.device), a.to(b.device)

    def _presence(self, H):
        """ПРИСУТСТВИЕ (L2) — разреженное объяснение волны поля `H` сборками (быстрый LCA, 0 синаптических матриц M×M!)."""
        torch, _dev = torch_device()
        m = self._m
        if m == 0:
            return self.x.clone()
        live = self.live[:m]
        Zc = self._Zc
        # Noise in the projection depends on the *incident* power. Assuming
        # a full field here would silence an otherwise coherent small patch.
        lam = self._floor(H)
        b = (Zc @ H.conj()).real / self.n - self.f[:m]
        u = self.u[:m].clone()
        cand = (live & ((b > 0.5 * lam) | (u > 0.5 * lam))).nonzero().flatten()
        if cand.numel() == 0:
            self.u[:m].mul_(0.75 ** _M_STEPS)
            return torch.zeros_like(self.x)
        bc, uc, Zsub = b[cand], u[cand], Zc[cand]
        fl = self.lvl[cand].round()
        ac = torch.where(uc > lam, uc.clamp(max=1.0), torch.zeros_like(uc))
        feedback = torch.zeros_like(bc)
        if self._mk_active and bool((ac > 0.0).any()):
            w_act = (ac.to(self.Z.dtype)[:, None] * self.Z[cand]).sum(dim=0)
            feedback = self._mk_feedback(cand, w_act)
        levels = torch.unique(fl)
        if len(levels) == 1:
            uc, ac = compete(self._compete, Zsub, bc, lam, _M_STEPS, uc, feedback=feedback)
        else:
            for level in levels:
                ix = (fl == level).nonzero().flatten()
                uc[ix], ac[ix] = compete(self._compete, Zsub[ix], bc[ix], lam, _M_STEPS, uc[ix], feedback=feedback[ix])
        self.u[:m].mul_(0.75 ** _M_STEPS)
        self.u[cand] = uc
        self.u[:m].mul_(live.to(self.u.dtype))
        out = torch.zeros_like(self.x)
        out[cand] = ac
        return out * self.live.to(self.x.dtype)

    def _decode_wave(self, y, rows, floor_min: float = 0.0):
        """Разреженное LCA-декодирование волны-отклика `y` из кристалла на популяции `rows`:
        1) Порог от нормы `y` пропорционален √(2·ln N) · (‖y‖ / n√2) — экстремум Гумбеля для перекрёстного шума кристалла
           (когда в `y` нет истинного сигнала, все отклики ≤ этого экстремума → 0 ложных срабатываний!).
        2) Когда сигнал есть, порог также не ниже эмпирического разброса приманок `med + g·1.4826·MAD` и `floor_min`.
        3) Выжившие сверх порога конкурируют через общее поле. → (выжившие, веса)."""
        torch, dev = torch_device()
        if rows.numel() == 0:
            z = torch.zeros(0, dtype=torch.float32, device=dev)
            return rows, z
        Zc = self.Z[rows] - self._axes()[rows]
        b = (Zc.conj() @ y).real / self.n
        y_norm = float(torch.linalg.vector_norm(y))
        if y_norm <= 1e-12:
            z = torch.zeros(0, dtype=torch.float32, device=dev)
            return rows[:0], z
        # Считаем дисперсию шума голограммы: для N случайных кодов Re<z_i, y>/n имеет σ_y = ‖y‖ / (n · √2)
        g = max(TWO_SIGMA, float(np.sqrt(2.0 * np.log(max(2.0, float(rows.numel()))))))
        sigma_y = y_norm / (self.n * float(np.sqrt(2.0)))
        lam = max(float(floor_min), 1.5 * g * sigma_y)
        if rows.numel() >= 3:
            med = float(b.median())
            mad = float((b - med).abs().median())
            lam = max(lam, med + g * 1.4826 * mad)
        on = b > lam
        rows, Zc, b = rows[on], Zc[on], b[on]
        if rows.numel() <= 1:
            return rows, b
        _, a = self._compete(Zc, b, lam, 40, limit=float("inf"))
        keep = a > 0.0
        return rows[keep], a[keep]

    # ── L3 тождество ──
    def _view_return(self, z, image=None):
        """После снятия фазы подсказки Re проверяет поворот, Im — знакомость вида."""
        center = z.conj() * self._read_hop(self._MK_tot, z)
        if image is not None:
            # Имя должно объяснить центр лучше, чем сам текущий ракурс.
            gain = (image - z).conj() * center
            if gain.real.mean() <= self._floor(gain):
                return 0j
        return complex((z.conj() @ center) / self.n)

    def _motion_return(self, z, image=None):
        return self._view_return(z, image).real

    def _ma_word_matches(self, z, words, limit: int = 8):
        """Единое чтение всех подтверждённых имён из MA для волны вида `z` (иерархия:
        «Шарик» ⊂ «собака» ⊂ «животное»). → [(word_row, image, match, power, returned), ...]
        в порядке убывания резонанса."""
        u = self._lat.hop(z)
        forward = self._residual(z, self._read_hop(self._MA_tot, u))
        resp = self._response(forward, words)
        above = (resp > self._grain_noise).nonzero().flatten()
        if not above.numel():
            return []
        order = above[resp[above].argsort(descending=True)[: int(limit)]]
        out = []
        for j in order.tolist():
            word = int(words[j])
            w = self.Z[word]
            v = self._lat.hop(w)
            back = self._read_hop(self._MA_tot, v)
            returned = self._residual(w, back)
            match = (z.conj() @ returned).real / self.n
            if match <= self._grain_noise + returned.norm() * float(np.sqrt(np.log(self.n))) / self.n:
                continue
            cross = (u.conj() * v)[self._lat.nbr].mean(1)
            direct = (w.conj() @ forward).real / self.n
            image = (back - direct * cross * w).sgn()
            power = match.square() * self.n / returned.norm().square()
            out.append((word, image, match, float(power.clamp_max(1)), returned))
        return out

    def _causal_names(self, z, words, *, target_word: int | None = None, max_hops: int = 4) -> list[tuple[str, float, bool]]:
        """Единый двухветвевой оператор K ⊕ Kᵀ на причинном порядке ME (Commit_Labs):
          • Kᵀ (назад по ME) — имена, данные предку (щенок → взрослая собака);
          • K  (вперёд по ME) — имена, данные потомку позже (взрослая собака → щенок).
        Возвращает все подтверждённые имена на всех уровнях иерархии `[(word_key, power, True), ...]`."""
        if not self._mk_active or not words.numel():
            return []
        center = z.conj() * self._read_hop(self._MK_tot, z)
        ret = (z.conj() @ center) / self.n
        if float(ret.real) <= HALF_SATURATED:
            return []
        c_unit = (center * ret.conj()).sgn()
        uz = self._lat.hop(z)
        fl_u = float(self._floor(uz))
        w_target = self.Z[target_word] if target_word is not None else None
        sz = float((w_target.conj() @ self._read_hop(self._MA_tot, uz)).real / self.n) if w_target is not None else 0.0
        found: dict[str, float] = {}

        for probe in (z, c_unit):
            if w_target is not None:
                cur = probe
                for _ in range(max_hops):
                    back_me = self._bond_read_back(self._ME_tot, cur)
                    if float(back_me.norm()) <= 1e-9:
                        break
                    u_pred = self._cue(back_me)
                    dot = float((uz.conj() @ u_pred).real / self.n)
                    reply = self._read_hop(self._MA_tot, u_pred)
                    fl_p = float(self._floor(reply))
                    sp = float((w_target.conj() @ reply).real / self.n)
                    if sp > sz + fl_p or (dot <= fl_u and sp > fl_p):
                        return [(self._key_at[target_word], 1.0, True)]
                    cur = u_pred
            cur = probe
            for _ in range(max_hops):
                nxt_me = self._bond_read(self._ME_tot, cur)
                if float(nxt_me.norm()) <= 1e-9:
                    break
                cur = self._cue(nxt_me)
                if self._motion_return(cur) <= HALF_SATURATED:
                    break
                for word, image, _match, power, _ret in self._ma_word_matches(cur, words):
                    if target_word is not None and word != target_word:
                        continue
                    if float((cur.conj() @ image).real / self.n) > HALF_SATURATED or self._motion_return(cur, image) > HALF_SATURATED:
                        wk = self._key_at[word]
                        if wk not in found or power > found[wk]:
                            found[wk] = power
                        if target_word is not None:
                            return [(wk, power, True)]
        return [(wk, pwr, True) for wk, pwr in sorted(found.items(), key=lambda kv: -kv[1])]

    def _causal_name(self, z, words, *, target_word: int | None = None, max_hops: int = 4):
        """Лучшее причинное имя из `_causal_names` (совместимость с `name_for`)."""
        hits = self._causal_names(z, words, target_word=target_word, max_hops=max_hops)
        return hits[0] if hits else (None, 0.0, False)

    def causal_diamond(self, wave_a, wave_b, max_hops: int = 6) -> list[dict]:
        """Причинный ромб `C[a] ∩ Cᵀ[b]` на волнах истории в ME без единой строки в ОЗУ (Commit_Labs):
        запаздывающая волна от `wave_a` вперёд (`K`) пересекается в `hop`-пространстве с опережающей
        волной от `wave_b` назад (`Kᵀ`). Возвращает промежуточные стадии `{step, overlap, wave}` строго
        в причинном интервале `a ≺ z ≺ b`."""
        za, zb = self._cue(wave_a), self._cue(wave_b)
        fwd, fwd_hop = [], []
        cur = za
        for _ in range(max_hops):
            nxt = self._bond_read(self._ME_tot, cur)
            if float(nxt.norm()) <= 1e-9:
                break
            cur = self._cue(nxt)
            if self._mk_active and self._motion_return(cur) <= HALF_SATURATED:
                break
            if float((cur.conj() @ zb).real / self.n) >= HALF_SATURATED:
                # Достигли границы b; предыдущие шаги в `fwd` — кандидаты интервала a ≺ z ≺ b
                if float((cur.conj() @ za).real / self.n) < HALF_SATURATED:
                    fwd.append(cur)
                    fwd_hop.append(self._lat.hop(cur))
                break
            fwd.append(cur)
            fwd_hop.append(self._lat.hop(cur))
        if not fwd:
            return []

        # Опережающий проход назад от `zb` (Kᵀ): каждый шаг читает `hop(предок)` из ME
        # и пересекает его с `hop(fwd)` (прямым конусом от `za`).
        found = {}
        frontier = [zb]
        for _ in range(max_hops):
            next_frontier = []
            for target in frontier:
                prv = self._bond_read_back(self._ME_tot, target)
                if float(prv.norm()) <= 1e-9:
                    continue
                u_prv = self._cue(prv)
                fl = float(self._floor(u_prv))
                for i, (f, fh) in enumerate(zip(fwd, fwd_hop)):
                    ov = float((fh.conj() @ u_prv).real / self.n)
                    if ov > max(4.0 * fl, 0.15) and i not in found:
                        if (float((f.conj() @ za).real / self.n) < HALF_SATURATED and
                                float((f.conj() @ zb).real / self.n) < HALF_SATURATED):
                            found[i] = {"step": i + 1, "overlap": round(ov, 4), "wave": f}
                            next_frontier.append(f)
            if not next_frontier:
                break
            frontier = next_frontier
        return [found[i] for i in sorted(found)]

    def _same_view(self, r, cue):
        """У прежнего образца должно хватить прожитого изменения на остаток нового вида."""
        if self._same_phase((self.Z[r].conj() @ cue).real / self.n):
            return True
        if r not in self._views:
            return False
        power, motion = timewaves.view_power(self._views[r], cue, self._lat.omega)
        return bool(1 - power < motion.clamp_max(HALF_SATURATED))

    def _identify(self, pop, c) -> tuple:
        rows, b, u, a = self._settle(pop, c)
        if rows.numel() == 0:
            return None, 0.0, False
        j = int(u.argmax())
        r = int(rows[j])
        mine = float(((self.Z[r] - self._axes()[r]).conj() @ self.Z[r]).real) / self.n
        usual, chance = self._lures(pop, c)
        ctx = 1.0 if int(self.area[r]) == PLACE else float(self._context(rows[j:j + 1])[0])
        e = ctx * min(1.0, max(0.0, (float(b[j]) - usual) / max(mine - usual, 1e-12)))
        familiar = float(b[j]) > chance and float(a[j]) > HALF_SATURATED and ctx > HALF_SATURATED
        return r, (1.0 if familiar else e), familiar

    def _lures(self, pop, c) -> tuple:
        bound = TWO_SIGMA / float(np.sqrt(2.0 * self.n))
        n_pop = int(pop.numel())
        if n_pop < 3:
            return 0.0, bound
        Zc = self.Z[pop] - self._axes()[pop]
        # Верхняя оценка шума по всей популяции без выборки и попарной матрицы.
        g = max(TWO_SIGMA, float(np.sqrt(2.0 * np.log(n_pop))))
        bound = g / float(np.sqrt(2.0 * self.n))
        b = (Zc.conj() @ c).real / self.n
        med = b.median()
        return float(med), max(bound, float(med + g * 1.4826 * (b - med).abs().median()))

    def explain(self, area: int, cue, floor: "int | None" = None) -> tuple:
        """Ключ, знакомость и подтверждение тождества. Знакомый вид может не иметь ключа."""
        m = self._m
        pop = self.live[:m] & (self.area[:m] == area)
        if floor is not None:
            pop &= self.lvl[:m] == float(floor)
        c = self._cue(cue)
        r, e, familiar = self._identify(pop.nonzero().flatten(), c)
        same = self._same_view(r, c) if area == THING and r is not None else familiar
        if area == THING and not same and self._mk_active:
            response = self._view_return(c)
            e = max(e, min(1., response.imag))
            if response.real > HALF_SATURATED:
                return None, e, True
        return self._key_at[r] if r is not None else None, e, same

    # ── запросы подсказкой (L2, только чтение) ──
    def surfaced(self, cue, floor: int, besides=()) -> list:
        """Что всплыло: целые этажа `floor`, пробившие экстремум приманок `_lures` (L3) и выжившие в LCA!
        Масштабно-инвариантно по числу осцилляторов `n`: при `n = 16 384` отсекает случайный фон служебных слов
        и поднимает только действительно резонансные эпизоды (обычно 3–7 строк вместо 25)."""
        m = self._m
        if m == 0:
            return []
        pop = self.live[:m] & (self.area[:m] == CHUNK) & (self.lvl[:m] == float(floor))
        for k in besides:
            if k in self:
                pop[self._r(k)] = False
        idx = pop.nonzero().flatten()
        if idx.numel() == 0:
            return []
        # В surfaced(): ассоциативное припоминание нескольких релевантных эпизодов (1.5σ сверх медианы приманок):
        # при n = 16 384 (шумовой пол 0.011) 2σ давало лишь 0–2 эпизода, а 1.35σ уверенно поднимает 3–6 ближайших
        # смысловых эпизодов и всё ещё чисто отсекает 90% постороннего фона!
        c = self._cue(cue)
        Zc = self.Z[idx] - self._axes()[idx]
        b = (Zc.conj() @ c).real / self.n
        if idx.numel() >= 3:
            med = float(b.median())
            mad = float((b - med).abs().median())
            floor_bar = max(TWO_SIGMA / float(np.sqrt(2.0 * self.n)), med + 1.35 * 1.4826 * mad)
        else:
            floor_bar = TWO_SIGMA / float(np.sqrt(2.0 * self.n))
        rows, _b, _u, a = self._settle(idx, c, floor_bar=floor_bar)
        res = sorted(((self._key_at[int(r)], float(v)) for r, v in zip(rows.tolist(), a.tolist()) if v > 0.0),
                     key=lambda kv: -kv[1])
        return res[:6]

    def _expect(self, incoming):
        """Подпитка через ту же среду, в которой рассеивается остаток.
        В единицах энергии одной волны проводимость по мощности 1/(1+Q).
        """
        if self._heat is not None:
            incoming = incoming * (1. + self._heat).rsqrt()
        self._pending = incoming if self._pending is None else self._pending + incoming

    def _recurrent_current(self, rest, pressure):
        """Самоподдержание непогашенного ожидания на связях `MA + ME` (эффект Зейгарник).

        Возврат начинается при returned > power. Полный баланс
        требует ещё покрытия потерь на каждом возбуждённом узле и запаса
        работы после нагрева и давления. При равенстве мощностей направление
        всё ещё может меняться за счёт ME. См. scripts.expectation_modes.
        """
        bonds = self._MA_tot + self._ME_tot
        transmission = (1. + self._bond_power(bonds)).rsqrt()
        _, echo = self._round_trip(bonds, transmission * rest)
        echo = transmission * echo
        power = rest.norm().square()
        returned = (rest.conj() @ echo).real
        excess = (returned - power).clamp(0., float(self.n))
        available = excess / ((1. + self._heat) * (1. + pressure))
        local = cancellation_gain((rest.conj() * echo).real, rest.abs().square())
        sustained = rest * local
        forward = self._read_hop(self._ME_tot, self._lat.gather(rest))
        if self._absorbed is not None:
            forward = forward - self._cancelled(self._absorbed, forward)
        drive = sustained + self._cancelled(rest, forward)
        work = (1. - _KEEP**2) * sustained.norm().square().minimum(available)
        overlap = _KEEP * (rest.conj() @ drive).real.clamp_min(0.)
        root = (overlap.square() + work * drive.norm().square()).sqrt()
        return drive * (work / (overlap + root).clamp_min(1e-30))

    def _dissipate(self, pressure=0.):
        """За зерно из свободной волны уходит (1−κ²)‖P−A‖²/n.
        Погасившиеся составляющие не нагревают среду. Остывание идёт
        в то же время восстановления, что и у проводимости сборок.
        """
        rest = self.expectation()
        loss = rest.norm().square() * ((1. - _KEEP**2) / self.n)
        self.holding_loss = self.holding_loss + loss
        self._heat = loss if self._heat is None else self._heat * _RECOVER + loss
        current = self._recurrent_current(rest, pressure)
        # Работа добавки к κR. Ортогональная часть тока тоже стоит энергии.
        work = (current.conj() @ (2 * _KEEP * rest + current)).real / self.n
        self.return_energy = self.return_energy + work
        self._pending.mul_(_KEEP)
        self._pending.add_(current)
        if self._absorbed is not None:
            self._absorbed.mul_(_KEEP)

    def expectation(self):
        """Неподтверждённая часть ожидания в фазах рецепторов, до переноса в MM."""
        return self._pending if self._absorbed is None else self._pending - self._absorbed

    def _resonant_gain(self, response):
        """Контраст откликов над флуктуациями одной квадратуры. Усиления нет."""
        power = response.square() + .5 / self.n
        return power / power.max()

    def _induced(self, currents, acoustic):
        """Каждый рецептор возбуждает собственный ответ MA до сложения.

        Непогашенный фронт избирательно пропускает согласованные отклики.
        При отсутствии следа проницаемость всех направлений одинакова.
        Вход в кристалл и запись опыта этим ослаблением не затронуты.
        """
        # Сравниваем токи в единицах непрерывного источника. Если ухо
        # передало лишь старый хвост без притока, он не соревнуется со светом.
        k = len(self._incident)
        if k:
            currents = [y * (acoustic / (1. - _KEEP)) for y in currents[:k]] + currents[k:]
        rest = self.expectation()
        if rest is not None and len(currents) > 1:
            torch, _ = torch_device()
            y = torch.stack(currents)
            # Направление слабее единичной флуктуации не нормируем до полного.
            modes = y * (np.sqrt(self.n) / (1. + y.abs().square().sum(1, keepdim=True)).sqrt())
            gain = self._resonant_gain(self._projection(rest, modes))
            return (1. - _KEEP) * (y * gain[:, None]).sum(0)
        return (1. - _KEEP) * sum(currents)

    def _anticipate(self, contacts, incoming, source, observed, diffracted=None):
        """Встречаются только физический вход и ответ уже прожитых связей.

        Согласованные проекции в одном направлении складываются, встречные
        вычитаются. До записи текущего перехода ME ещё не знает его исход.
        Ни собственное движение в MM, ни воспроизведение не служат уликой.
        """
        # Уровень источника заряжает резонатор за зерно на (1−κ).
        # Для отдельного падающего импульса передача по амплитуде t
        # задаётся балансом порта κ² + t² = 1.
        ahead = self._reflection(source, 1., 1. - _KEEP, diffracted, impulse=_TRANSMIT)
        self._expect(incoming + ahead)
        rest = self.expectation()
        match = self._resonance(rest, contacts, observed, absorbed=self._absorbed)
        # Счётчик наблюдателя. Измеряем непосредственно в момент встречи,
        # до следующей подпитки и независимо от частоты съёмки.
        released = (match.conj() @ (2*rest - match)).real / self.n
        self.confirmed_energy = self.confirmed_energy + released
        self._absorbed = match if self._absorbed is None else self._absorbed + match

    def orienting(self) -> bool:
        # По Коши 2n·проекция² ≤ 2‖волна‖². Ниже точности gain остаётся единицей.
        motion = self._motion_unmet if self._efference is None else self._efference[1]
        return any(w is not None and 2 * float(w.norm())**2 > np.finfo(np.float32).eps
                   for w in (self.expectation(), motion, self._matched))

    def orient(self, cues, drive=None, *, spatial_power=None) -> np.ndarray:
        """Перераспределение тока видимых клеток. Для пробы входы единичны."""
        torch, _ = torch_device()
        z = self._probe_waves(cues)
        gain = self._tuned(THING, z)
        drive = np.ones(len(cues)) if drive is None else np.asarray(drive)
        rest = self.expectation()
        motion = self._motion_unmet if self._efference is None else self._efference[1]
        if not len(cues) or (rest is None and self._matched is None and motion is None):
            return drive * gain
        # Пробные виды глаза имеют единичную амплитуду. Снимаем мощность
        # только в совпавшей моде, не перенормируя её на самое сильное пятно.
        if self._matched is not None:
            # Измерение в MM прошло через нормировку фазы hop. Линейный
            # gather до этой нормировки может давать другой знак перекрытия.
            # The same neighbor sum as lat.hop, with no expanded copy of
            # all incidents at every bond for each proposed gaze direction.
            modes = parallel_bonds.hop(self._lat, z)
            proj = self._projection(self._matched, modes)
            gain = gain * (1 - proj).clamp_min(0.).square().cpu().numpy()
        if motion is not None:
            # Прогноз собственного движения влияет на выбор пробы глазом.
            # Вход, память и обратная тяга MM от этого чтения не меняются.
            prior = self._gather_back(motion)
            rest = prior if rest is None else rest + prior
        if rest is not None and drive.any():
            # Та же проницаемость, что у входов MA. На карте конкурируют
            # доли уже пришедшего тока, поэтому деление клетки на две
            # с тем же видом не меняет её суммарный отклик.
            response = self._projection(rest, z)
            if self._absorbed is not None:
                # Поглощение не источник. При отрицательном перекрытии
                # с погашенной модой доступно не больше, чем пришло.
                response = response.minimum(self._projection(rest + self._absorbed, z))
            if spatial_power is not None:
                # Independent image and location afferents share one incident
                # current. Neither has an additional source of motor power.
                local = torch.as_tensor(spatial_power, dtype=response.dtype, device=response.device)
                response = (response.square() + local).sqrt()
            transmitted = drive * self._resonant_gain(response).double().cpu().numpy()
            drive = transmitted * (drive.sum() / transmitted.sum())
        return drive * gain

    def tuned(self, area: int, cues) -> np.ndarray:
        return self._tuned(area, self._probe_waves(cues))

    def _probe_waves(self, cues):
        torch, _dev = torch_device()
        phases = torch.as_tensor(cues, device=self.H.device, dtype=torch.float32)
        return torch.polar(torch.ones_like(phases), phases)

    def _tuned(self, area, z):
        torch, _dev = torch_device()
        if self._forecast is not None and len(z):
            # Направления даёт сам глаз. Для проекции прогноза зрительные строки не нужны.
            a = self._projection(self._forecast, z)
            return (1. - (a.max() - a).clamp_max(1.)).cpu().numpy()
        weights = self._inside(area)
        rows = weights.nonzero().flatten()
        if rows.numel() == 0 or not len(z):
            return np.ones(len(z))
        # Тот же фон области и уровня, что и при возбуждении сборок.
        background = self._axes()[rows]
        T = weights[rows].to(self.Z.dtype) @ (self.Z[rows] - background)
        g = (z.conj() @ T).real / (torch.linalg.vector_norm(z, dim=1) * torch.linalg.vector_norm(T)).clamp_min(1e-12)
        s = 1.0 - torch.prod(1.0 - weights[rows].clamp(0.0, 1.0))
        return (1.0 - s * (1.0 - g.clamp(0.0, 1.0))).cpu().numpy().astype(float)

    # ── L4–L8, L10: один шаг зерна на чистой волне 10D кристалла (0 матриц E/A/K/P!) ──
    def _residual(self, z, wave):
        """Компонента волны вне собственной проекции единичного входа."""
        return wave - z * ((z.conj() @ wave).real / self.n)

    @property
    def _grain_noise(self):
        """Шум одной записи длительностью в зерно, в единицах амплитуды."""
        return TWO_SIGMA * (GRAIN_S / TAU_S) / float(np.sqrt(2 * self.n))

    def _response(self, wave, rows):
        return self._projection(wave, self.Z[rows])

    def _floor(self, wave):
        return TWO_SIGMA * wave.norm() / (self.n * float(np.sqrt(2.0)))

    def _projection(self, wave, z):
        """Положительная проекция сверх пола шума этой волны."""
        return ((z @ wave.conj()).real / self.n - self._floor(wave)).clamp_min(0.0)

    def _wave_feed(self, out_vec, m: int):
        """Волновая подача через кристалл `ME + MA`: out_vec (m,) → вектор подачи (m,)."""
        torch, dev = torch_device()
        # 1) Выводим суперпозицию активных волн в кристалл (одно матричное чтение O(active · n)!)
        act = (out_vec > 0.0).nonzero().flatten()
        if m == 0 or not act.numel():
            return torch.zeros(m, dtype=torch.float32, device=dev)
        src_w = (out_vec[act].to(self.Z.dtype)[:, None] * self.Z[act]).sum(dim=0)
        # ── L4: волновая подача через полную воду кристалла ME + MA (быстрое + глубокая память после сна!) ──
        y = self._bond_read(self._ME_tot + self._MA_tot, src_w)
        # Встречная волна снимает собственное эхо до проекции на сборки.
        y = y - self._cancelled(y, src_w)
        sc = self._response(y, slice(m))
        # Доли тока пропорциональны мощности. Суммарная доля — амплитуда отклика, не более единицы.
        amplitude = sc.norm()
        feed = sc.square() / (amplitude * amplitude.clamp_min(1.)).clamp_min(1e-30) * out_vec.sum()
        if self.H_goal is not None:
            # Цель перераспределяет только уже пришедший ток.
            rows = ((feed > 0) & self.live[:m]).nonzero().flatten()
            if rows.numel():
                back = self._backward(self.H_goal, rows) + self._passage(self.H_goal, self.Z[rows])
                focus = feed[rows] * back
                if focus.any():
                    feed[rows] = focus * (feed[rows].sum() / focus.sum())
        return feed

    def _clamp_wave(self, wave, z, level):
        """Вход меняет H одним фронтом. При чтении прогноза снимаем слышимое эхо входа."""
        for _ in range(_M_STEPS if level == 0. else 1):
            error = level - (z.conj() @ wave).real / self.n
            if level == 0.:
                if error.min() >= -self._floor(wave):
                    break
                error = error.clamp_max(0.)  # Противофаза не подтверждает ожидание.
            front = error.to(z.dtype) @ z
            response = (z.conj() @ front).real / self.n
            wave = wave + self._gain(error, response) * front
        return wave

    def _step_grain(self, ci, Zs, free, aff, new_alpha, pressure: float):
        """Один шаг зерна Δ = 30 мс на чистой 10D кристаллической волне (L4–L10, 0 матриц M×M!)."""
        torch, dev = torch_device()
        m = self._m
        keep = _KEEP
        room = self.n * (1.0 - keep * keep)
        J0 = self.x_min * (1.0 - keep) / GRAIN_S
        moments = GRAIN_S / MOMENT_S
        geo = self._geo

        # ── L4 подача ──
        x0 = self.x[:m].clone()
        live = geo.live
        awake = (1.0 - self.f[:m]).clamp(0.0, 1.0)
        out = x0 * awake * ((1.0 - keep) / GRAIN_S)
        fm = (self.f[:m] * live).sum() / live.sum().clamp_min(1.0)
        homeo = torch.where(self.f[:m] > 0, fm / (fm + self.f[:m]).clamp_min(1e-12), torch.ones(m, device=dev))
        gate = free[:m] * (1.0 - x0) * (1.0 - self.dep[:m]) * homeo * awake / (1.0 + float(pressure))
        o = (self.Z[:m] @ self.H.conj()).real / self.n
        feed_all = self._wave_feed(out, m)
        # External inputs may coexist with a still emitting assembly.
        autonomous = (free[:m] > 0.) & (aff[:m] == 0.)
        feed_ign = self._wave_feed(out * self.ign[:m] * autonomous, m)
        if self.H_play is not None:
            feed_all = feed_all + echo.play(self, free, keep)
        J = (feed_all + J0 * (aff[:m] - o.clamp(min=0.0) / self.x_min).clamp(min=0.0)) * gate
        through = feed_ign * gate

        # ── L5 поле на 10D квазикристалле Z[τ]¹⁰ ──
        Jd = J * geo.drive
        jj = (Jd * Jd).sum()
        s = jj / (jj + J0 * J0)
        D = self.Z[:m].T @ (Jd * GRAIN_S).to(self.Z.dtype) if m > 0 else torch.zeros_like(self.H)
        kH = self.H
        # До внешнего входа ‖kH + gD‖² = ‖kH‖² + room·s.
        # Не занятая током доля потерь остаётся потерей.
        dd, bb = D.abs().pow(2).sum(), (kH.conj() * D).real.sum()
        g = torch.where(dd > 0, (torch.sqrt((bb * bb + dd * room * s).clamp(min=0.0)) - bb) / dd.clamp_min(1e-30),
                        torch.zeros_like(dd))
        bar = self._floor(kH)
        self.pull[:m].copy_(self.pull[:m] * keep + J * (GRAIN_S * g))
        route = (self.pull[:m] > bar).to(torch.int8) * (1 + (2.0 * through <= J).to(torch.int8))
        H_new = kH + D * g
        if Zs.numel() > 0:
            H_new = self._clamp_wave(H_new, Zs, 1.0)
        self.H.copy_(H_new)
        return self._after_grain(m, x0, ci, free, new_alpha, moments, route, autonomous)


    def _after_grain(self, m: int, x0, ci, free, new_alpha, moments: float, route, autonomous):
        """L2 присутствие, L6 ресурс, L7 следы, L8 запись в кристалл ME/MA/MK, L10 зажигание."""
        torch, dev = torch_device()
        geo = self._geo
        u0 = self.u[:m].clone()
        x = self._presence(self.H)[:m]
        self.x[:m].copy_(x)

        # Со-присутствие интегрируется за каждое зерно. Выбор каждого
        # третьего терял короткие встречи в зависимости от фазы часов.
        # Внешний ток уже выделен при подаче. Внутренним сборкам не приписываем вход.
        held = x * (1 - free[:m]) * (self.area[:m] != WORD)
        around = self.trace[:m] * geo.place
        h_idx = (held > 0.0).nonzero().flatten()
        if h_idx.numel():
            w_h = (held[h_idx].to(self.Z.dtype)[:, None] * self.Z[h_idx]).sum(dim=0)
            # Когда отклик превышает вход, его избыточная мощность замедляет запись.
            # Иначе один долгий взгляд заглушает в MK все краткие сигналы.
            y_h = self._bond_read(self._MK_tot, w_h)
            match = (w_h.conj() @ y_h).real / w_h.abs().square().sum().clamp_min(1e-12)
            step = moments / (1 + (match - 1).relu().square())
            self._bond_write_both(self.MK[0], self._MK_tot, w_h, w_h * step)
            p_idx = (around > 0.0).nonzero().flatten()
            if p_idx.numel():
                ar_n = around[p_idx] / torch.linalg.vector_norm(around[p_idx]).clamp_min(1e-12)
                w_p_n = (ar_n.to(self.Z.dtype)[:, None] * self.Z[p_idx]).sum(dim=0)
                for rh in h_idx.tolist():
                    wh_val = float(held[rh]) * moments
                    rp = self._row_phase(rh)
                    both = self._bond_write(None, w_p_n, rp * wh_val)
                    self._deposit(self.MK[0], self._MK_tot, self._bond_write(both, rp * wh_val, w_p_n))
                    self.place_wt[rh] += wh_val
            self._mk_active = True

        # L6: усталость и депрессия
        spent = x.clamp(max=1.0)
        self.f[:m].lerp_(spent, 1 - FATIGUE_KEEP ** moments)
        self.dep[:m].copy_((self.dep[:m] + HALF_SATURATED * x * (1.0 - self.dep[:m]) * moments
                            - self.dep[:m] * (GRAIN_S / TAU_REC_S)).clamp(0.0, 1.0))

        # L8: запись порядка «раньше» (ME[0]) и со-удержания (MA[0]) прямо в связи кристалла
        alpha = torch.zeros(m, dtype=torch.float32, device=dev)
        if ci.numel() > 0:
            alpha[ci] = new_alpha * (1.0 - u0[ci].clamp(0.0, 1.0))
        onset = alpha > 0.0
        ev = onset.to(x.dtype)
        sounding = (1.0 - free[:m]) * geo.live
        # Само событие оставляет след в MK. В MA остаётся совместный опыт.
        a_idx = onset.nonzero().flatten() if ci.numel() else ci
        has_onset = bool(a_idx.numel())
        if has_onset:
            self._mk_active = True
            for r_j in a_idx.tolist():
                al = float(alpha[r_j])
                z = self.Z[r_j]
                self._bond_write_both(self.MK[0], self._MK_tot, z, z * (al * GRAIN_S / TAU_S))
                fl_j = round(float(self.lvl[r_j]))
                c_mask = self.live[:m] & (self.lvl[:m].round() == fl_j) & (self.ctx[:m] > 0.0)
                c_mask[r_j] = False
                c_idx = c_mask.nonzero().flatten()
                if c_idx.numel():
                    w_ctx = (self.ctx[c_idx].to(self.Z.dtype)[:, None] * self.Z[c_idx]).sum(dim=0)
                    self._sense_write(order=self._bond_write(None, w_ctx, self.Z[r_j] * al))

        # L7: следы контекста
        other_ctx = torch.zeros(m, dtype=torch.float32, device=dev)
        if has_onset:
            for fl_v in torch.unique(self.lvl[:m][alpha > 0.0].round()).tolist():
                sel = (self.lvl[:m].round() == fl_v)
                s_al = float((alpha * sel.to(alpha.dtype)).sum())
                other_ctx = torch.where(sel, (s_al - alpha).clamp(0.0, 1.0), other_ctx)
        for tr, kp, oth in ((self.ctx, geo.ckeep, other_ctx), (self.trace, geo.tkeep, 0.0)):
            t1 = tr[:m] * kp * (1.0 - oth)
            t1 = t1 * (t1 >= self.x_min)
            tr[:m].copy_(torch.maximum(t1 + ev * (1.0 - t1), sounding))

        # An ignition lasts exactly while its free assembly is emitting.
        # Its strength is already in x. Do not impose a second refractory
        # clock on top of membrane competition, depression and fatigue.
        active = (x > 0.) & autonomous
        lit = active & (x0 <= 0.)
        sustained = active & (self.ign[:m] > 0.)
        if self._spectral:
            for row in (lit & (self.area[:m] == CHUNK)).nonzero().flatten().tolist():
                echo.start(self, row)
        self.ign[:m].copy_(lit | sustained)
        return torch.where(lit, 1 + route, -sustained.to(torch.int8))

    # ── L9 сумма ──
    def _instar(self, on) -> None:
        torch, _dev = torch_device()
        ended = False
        word_waves = [self.Z[e.row] for e in on if not e.dream and self._key_at[e.row].startswith(_AREAS[WORD])]
        for e in on:
            r, zin = e.row, e.wave
            ended |= self._k >= e.end and not any(
                other.row == r and other.continued and other.end > self._k for other in on)
            if zin is None:
                continue
            w = self.x[r] * (GRAIN_S / TAU_S)
            if self._key_at[r].startswith(_AREAS[THING]) and not e.dream:
                # Постоянная мода экспозиции и вычитаемый из неё взгляд имеют одну меру времени.
                dt = e.fraction(self._k - 1) * GRAIN_S
                w = dt / TAU_S
                if not e.continued and e.start == self._k - 1:
                    # A new fixation can start on the same row in the same
                    # grain. Fold the previous tail before replacing its anchor.
                    if r in self._views:
                        self._fold_views([r])
                    confirmed = [self.Z[self._r(k)] for k, _, same in self.now().names_for(zin) if same and k in self]
                    self._view_link[r] = [zin, self._cue(sum(confirmed)) if confirmed else None, zin]
                link = self._view_link.get(r)
                if link is None:
                    link = [zin.clone(), None, zin.clone()]
                    self._view_link[r] = link
                elif link[2] is None:
                    link[0] = zin.clone()
                    link[2] = zin.clone()
                for w_wave in word_waves:
                    if link[1] is None:
                        link[1] = w_wave.clone()
                    elif float((link[1].conj() @ w_wave).real / self.n) <= HALF_SATURATED:
                        # Иерархия имён в одной волне-суперпозиции («Шарик» ⊕ «собака»):
                        # добавляем ортогональное новое слово без перенакопления того же слова.
                        link[1] = self._cue(link[1] + w_wave)
                # Многосегментная эволюция в одной длинной фиксации: как только прошлый кадр
                # `link[0]` стал ортогонален началу сегмента `link[2]`, а новый `zin` непрерывен
                # с `link[0]` — сворачиваем полную завершённую дугу в MK+ME и начинаем следующую.
                if r in self._views:
                    at_end = float((link[2].conj() @ link[0]).real / self.n) <= float(self._floor(link[2]))
                    if at_end and float((link[0].conj() @ zin).real / self.n) > HALF_SATURATED:
                        prev_z = link[0]
                        self._fold_views([r])
                        link[2] = prev_z
                self._views[r] = timewaves.observe(self._views.get(r), zin, self._lat.omega, dt)
                link[0] = zin
            self._changed.add(r)
            self.lex[r] += w * zin
            self.wt[r] += w
        # Только затронутые входами строки. Интервалы разных органов могут пересекаться.
        if ended and self._changed:
            touched = torch.as_tensor(sorted(self._changed), device=self.Z.device)
            self._changed.clear()
            h_idx = touched[self.live[touched] & (self.wt[touched] > 0.0)]
            if h_idx.numel():
                values = self.lex[h_idx]
                z = values / values.abs().clamp_min(1e-12)
                moved = (z - self.Z[h_idx]).abs().amax(1) > 1e-3
                if bool(moved.any()):
                    self.Z[h_idx[moved]] = z[moved]
                    self._restructure()

    def _propagate(self):
        """Прошлый фронт рассеивается на уже прожитом порядке до записи следующего."""
        wave = self._lat.step(self.H, area=self.medium.area)
        if self._front is None:
            return _KEEP * wave
        source = self.return_front() * self._front.scatter
        return _KEEP * wave + self._reflection(source, 1., (1 - _KEEP) * wave.abs())

    def _reflection(self, source, level, amplitude, diffracted=None, *, impulse=None):
        """Отклик прежнего порядка без записи следующего фронта."""
        bonds = self._ME_tot
        # По Коши |ответ|² ≤ среднему |связь|² × среднему |вход|².
        # Сумма нескольких рецепторов может превышать единичную волну.
        reply = amplitude * self._read_hop(bonds, source)
        power = bonds.norm(dim=1).square() / self._lat.k
        power = power * source.abs().square()[self._lat.nbr].mean(1)
        if diffracted is not None:
            # Общее сопротивление ограничивает модуль суммы на узле
            # большей из двух амплитуд передачи.
            power = (power.sqrt() + diffracted.abs()).square()
            reply = reply + (amplitude if impulse is None else impulse) * diffracted
        gain = level * (1 + level**2 * power).rsqrt()
        return gain * reply

    def _diffracted(self, z, reply):
        """Вход возбуждает отклик только своей разрешимой синфазной долей.

        Измеряем коэффициент передачи в единицах падающей волны.
        Саму падающую волну вычитаем со всей её комплексной фазой.
        """
        power = z.norm().square().clamp_min(1.e-30)
        transfer = (z.conj() @ reply) / power
        # Проекция на вход и обратно. Для согласованных единичных
        # направлений каждый ход даёт cos θ. Вычитаем шум одной
        # квадратуры в тех же относительных единицах до обоих ходов.
        coherent = (transfer.real - TWO_SIGMA / np.sqrt(2 * self.n)).clamp_min(0.)
        share = coherent.square() * power / reply.norm().square().clamp_min(1.e-30)
        return share * (reply - z * transfer)

    def spatial_return(self, z, source):
        """Чтение рисунка по физическому току и его проекции, без записи."""
        if self._imprint is None:
            return z * 0
        rest, x, p = self._imprint.unbind()
        if self._imprint_tot is not None:
            rest = self._imprint_tot
        return self._diffracted(z, self._read_hop(rest + x - p, source))

    def recall_front(self, z):
        """Отклик на единичную подсказку без записи или продвижения времени.

        Для одного фронта из покоя приток равен самому источнику. Как при
        встрече в _anticipate, MA и отражение ME имеют общий масштаб.
        Собственная проекция подсказки не входит в вызванный образ.
        """
        source = self._lat.hop(z)
        return self._residual(z, self._read_hop(self._MA_tot, source)
                              + self._reflection(source, 1., 1., self.spatial_return(z, source)))

    def _turn(self, waves, strength, incoming=None, carried=None, words=0., *, optical=0, association=None):
        """Ориентированная площадь двух соседних фронтов на каждой локальной связи."""
        del strength
        prev = self._front
        # Ухо отдаёт приток за действительное время контакта. Только для
        # источников с одним R восстанавливаем его на часах кристалла.
        raw = now = 0
        if self._incident:
            fresh = sum(j for _, _, _, j in self._incident if j is not None)
            traces = [z for z, _, _, j in self._incident if j is None]
            if traces:
                raw = sum(traces)
                fresh = fresh + (raw if prev is None else raw - _KEEP * prev.raw)
            sound_level = sum(a for _, a, _, _ in self._incident)
            phase = self.medium.wire(fresh.sgn(), EAR)
            now = phase * sound_level
        # Сначала переносятся отдельные входы, затем складываются токи.
        # Фаза суммы потеряла бы величину движения единственного сустава.
        modes, contacts = [], []
        z = u = 0
        if self._incident:
            modes.append(self._lat.hop(phase) * sound_level)
            contacts.append(now)
            z, u = now, modes[-1]
        # The optical and skin projections already reached MA on this grain.
        # Only the ear has a different phase here (fresh current above).
        if carried is None:
            for x, w in waves[len(self._incident):]:
                modes.append(w * self._lat.hop(x))
                contacts.append(w * x)
                z, u = z + contacts[-1], u + modes[-1]
        else:
            stimulus, projected = carried
            contacts.extend(stimulus.unbind())
            modes.extend(projected.unbind())
            z, u = z + stimulus.sum(0), u + projected.sum(0)
        scatter = 1. if prev is None else timewaves.scattering_phase(prev.source, u, prev.scatter)
        order = None
        if prev is not None:
            # У обоих направлений одна фаза, уже измеренная при отправке.
            turn = timewaves.bond_turn(prev.observed, z, self._lat.nbr,
                                       sources=(prev.source * prev.scatter, u * prev.scatter))
            order = turn * (GRAIN_S / TAU_S)
        if self._imprint is None:
            self._imprint = self.H.new_zeros((3, self.n, self._lat.k))
            self._imprint_ladder, self._imprint_tot = self._new_trace()
        old_r0 = self._imprint[0].clone()
        fast_reply = timewaves.step_imprint(self._imprint, z, u, self._lat.nbr, GRAIN_S / TAU_S, order)
        deep = self._imprint_tot - old_r0
        self._imprint_tot.add_(self._imprint[0] - old_r0)
        reply = fast_reply + self._read_hop(deep, u) if bool(deep.any()) else fast_reply
        diffracted = self._diffracted(z, reply)
        if incoming is not None:
            fraction = 0.
            if self._incident:
                # The ear supplies an integrated trace. Only the fraction
                # replenished by this grain may recharge an expectation.
                trace = sum(x for x, _, _, _ in self._incident)
                fraction = self._gain(fresh, trace)
            # Для порядка ME существенен только приток в пришедших модах.
            # Изменение одного рецептора не возобновляет все соседние.
            flux = u if prev is None else self._resonance(u - prev.source, modes, u)
            # Удержание одного уровня не подаёт второй импульс ожидания:
            # удержание уже возникшего ожидания обеспечивает `_recurrent_current`.
            self._anticipate(contacts, self._induced(incoming, fraction) + words, flux * scatter, z,
                             diffracted * self._gain(flux, u))
        # Ухо объединено в одну моду. Затем идут измеренный свет и кожа.
        first = int(bool(self._incident))
        self._optical_range = slice(first, first + optical)
        self._front = _Front(raw, z, u, scatter, modes, diffracted)
        self._sense_write(association=association, order=order)

    def _simultaneous(self, waves, sources):
        """Один фронт MA. Все фазы читают связи до записи общего приращения."""
        torch, dev = torch_device()
        nbr = self._lat.nbr
        z = torch.stack([phase for phase, _ in waves])
        u = torch.stack(sources)
        strength = sum(a for _, a in waves)
        power = sum(a*a for _, a in waves)
        levels = np.asarray([a for _, a in waves], dtype=np.float64)
        rest = strength - levels
        step = -np.expm1(-GRAIN_S * levels * rest / (strength * TAU_S))
        floor = np.sqrt(np.maximum(1e-24, power - levels**2)) if len(waves) > 2 else rest
        a, rate, scale = torch.as_tensor(np.stack((levels, step, floor)), dtype=z.real.dtype, device=dev).unsqueeze(2)
        contacts = z * a
        total = contacts.sum(0)
        ops = parallel_bonds.kernels(self._MA_tot, nbr, u)
        prior = parallel_bonds.read(self._MA_tot, nbr, u, ops)
        projections = (z.conj() * prior).real.sum(1, keepdim=True) / self.n
        predictions = a * (prior - z * projections)
        delta = None
        if len(waves) > 1:
            # Independent inputs add powers. Coherent inputs give at most
            # one full image. Each input sees only the other receptors.
            other = total - contacts
            if len(waves) > 2:
                scale = torch.maximum(other.norm(dim=1, keepdim=True) * self.x_min, scale)
            error = (other / scale.clamp_min(1e-30) - prior) * rate
            delta = parallel_bonds.write(nbr, u, error, ops)
        return total, contacts, u * a, predictions, delta

    def _together(self, on, body, elastic=()):
        """Общее время входов. Каждый из них пишет в MA волну остальных без собственной."""
        held = {}
        for e in on:
            r = e.row
            if e.dream or self._key_at[r].startswith(_AREAS[CHUNK]):
                continue
            z = self.Z[r] if e.wave is None else e.wave
            weight = e.fraction(self._k)
            if r in held and e.window is not None:
                # The two sides of the same fixation are one contact in MA.
                prev, part = held[r]
                z, weight = (prev * part + z * weight) / (part + weight), part + weight
            held[r] = z, weight
        sound = [(self.medium.wire(z.sgn(), EAR), a) for z, a, _, _ in self._incident]
        # A camera boundary inside a grain does not introduce another eye.
        # Integrate receptor and bond currents independently.
        bands = []
        for entry in self._light:
            if entry.start != self._k:
                continue
            z, a = entry.wave, entry.level
            if z not in self._light_hops:
                self._light_hops[z] = self._eye_mode(z)
            mode = self._light_hops[z]
            # Coexisting sources remain independent. Only join successive
            # pieces of one channel at their common edge.
            for i, (last, prev, projected, part) in enumerate(bands):
                if last.spatial != entry.spatial or abs(last.window[1] - entry.window[0]) > _GRAIN_EPS:
                    continue
                share = a / (part + a)
                bands[i] = entry, prev.lerp(z, share), projected.lerp(mode, share), part + a
                break
            else:
                bands.append((entry, z, mode, a))
        light = [(z, a) for _, z, _, a in bands]
        waves = sound + light + list(held.values())
        # Если вещь удерживает узнанную идентичность и внешнее слово сейчас не звучит,
        # её волна-идентичность участвует в том же общем законе со-удержания MA.
        if not any(self._key_at[r].startswith(_AREAS[WORD]) for r in held):
            waves.extend((self._view_link[r][1], held[r][1]) for r in held
                         if self._key_at[r].startswith(_AREAS[THING]) and r in self._view_link and self._view_link[r][1] is not None)
        if self.H_goal is not None and any(self._same_phase((z @ self.H_goal.conj()).real / self.n)
                                           for z, _ in waves):
            self.clear_goal()
        # Skin phases are fixed until Z changes. The amplitude, incoming
        # current and all learned weights are still evaluated on every grain.
        eye_start = len(sound)
        held_start = eye_start + len(light)
        sources = [self._lat.hop(z) for z, _ in sound]
        sources.extend(mode for _, _, mode, _ in bands)
        sources.extend(self._lat.hop(z) for z, _ in waves[held_start:])
        felt = []
        self._strain = None
        for r, a in body.items():
            if a > 0.:
                if r not in self._skin_hops:
                    self._skin_hops[r] = self._lat.hop(self.Z[r])
                felt.append((self.Z[r], a * self.x_min))
                sources.append(self._skin_hops[r])
                if r in elastic:
                    extension = sources[-1] * felt[-1][1]
                    self._strain = extension if self._strain is None else self._strain + extension
        # Упругая отдача меняется на том же фронте, что и растяжение.
        # При U = ‖s‖²/2n и δs = MM†δm возвращающая сила идёт по −MM s.
        self._recoil = None
        if self._strain is not None and self.MM is not None:
            force = -self._read_hop(self._MM_tot, self._strain)
            self._recoil = self._passive_current(force, self._strain.norm().square())
        waves.extend(felt)
        if not waves:
            self._front = None
            return None, ()
        total, contacts, modes, predictions, delta = self._simultaneous(waves, sources)
        eye, ear, skin = self.medium.sites
        # A phrase must use the very same receptor currents. By the time
        # echo.observe runs the clock already points at the next grain.
        receptors = []
        if sound:
            acoustic = contacts[:len(sound)].sum(0)
            receptors.append(acoustic)
            self.H[ear] = self.medium.terminal(acoustic, EAR)
        # Keep the indices into the shared, pre-write MA read. An internal
        # word or an identity recalled alongside a view is not a receptor.
        # A directly supplied visual stimulus can model an optical port.
        # Codes of the same retinal exposure participate in associations
        # but cannot testify again as light, even when contrast is zero.
        standalone = {e.row for e in on if not e.derived and not e.dream}
        direct = [held_start + i for i, r in enumerate(held)
                  if r in standalone and self._key_at[r].startswith(_AREAS[THING])]
        views = light + [waves[i] for i in direct]
        if views:
            # Retinal currents are already wired. Directly presented views
            # are assembly codes, with their own coherent projection.
            drive = 0
            if light:
                retinal = contacts[eye_start:held_start].sum(0)
                receptors.append(retinal)
                drive = self.medium.terminal(retinal, EYE)
            if direct:
                drive = drive + self.medium.project(sum(contacts[i] for i in direct))
            self.H[eye] = drive
        if felt:
            tactile = contacts[-len(felt):].sum(0)
            receptors.append(tactile)
            self.H[skin] = self.medium.terminal(tactile, SKIN)
        # В порядке участвуют сами рецепторы. Имя, образ по памяти и сон
        # не становятся новым наблюдением и не учат моторные связи.
        # Слово возбуждает MA до встречи с ощущениями того же зерна.
        # Само слово не подтверждает вызванного им ожидания.
        words = [(1. - _KEEP) * predictions[held_start + i]
                 for i, r in enumerate(held) if self._key_at[r].startswith(_AREAS[WORD])]
        # Прогноз читается из прежнего состояния обеих компонент до записи фронта.
        prediction = predictions.sum(0)
        r, _, e = self.counterwave(total, prediction)
        released = ((r - e).conj() @ (r + e)).real.clamp_min(0)
        forecast = prediction * (released.sqrt() / total.norm().clamp_min(1e-12))
        seen = sound + views + felt
        if seen:
            skin_start = len(waves) - len(felt)
            # Slice the existing batches. Advanced indexing by a Python list
            # would transfer the same indices to the device three times.
            def measured(batch):
                if len(seen) == len(waves):
                    return batch[eye_start:]
                parts = [batch[eye_start:held_start]] if light else []
                parts.extend(batch[i:i+1] for i in direct)
                if felt:
                    parts.append(batch[skin_start:])
                if len(parts) < 2:
                    return parts[0] if parts else batch[:0]
                torch, _ = torch_device()
                return torch.cat(parts)

            rows = predictions.unbind()
            incoming = [*rows[:held_start], *(rows[i] for i in direct), *rows[skin_start:]]
            self._turn(seen, sum(a for _, a in seen), incoming,
                       (measured(contacts), measured(modes)), sum(words), optical=len(views), association=delta)
        else:
            self._front = None
            if words:
                self._expect(sum(words))
            self._sense_write(association=delta)
        return forecast, receptors

    # ── жизнь зёрнами ──
    def live_to(self, t: float, pressure: float = 0.0, *, with_activity=False) -> list:
        """Зажигания по зёрнам. С with_activity возвращаем и поле этого зерна,
        код −1 отмечает продолжающееся звучание.
        """
        torch, dev = torch_device()
        k_to = grain_of(t)
        if k_to <= self._k:
            return []
        self._flow()
        out = []
        holds = torch.ones(self.Z.shape[0], dtype=torch.bool, device=dev)
        while self._k < k_to:
            m = self._m
            world = {b for s in self._src + self._aff + self._light for b in (s[1], s[2])}
            aging = (self._k // AGE_GRAINS + 1) * AGE_GRAINS
            k_next = min([b for b in world | {aging} if self._k < b < k_to], default=k_to)
            on = [s for s in self._src if s[1] <= self._k < s[2]]
            if self._views:
                # Только следующий фронт отличает смену взгляда от продолжения.
                ongoing = {e.row for e in on if (e.continued or e.start < self._k)
                           and e.wave is not None and not e.dream}
                self._fold_views(self._views.keys() - ongoing)
            # Все входы меняют общие связи за одно зерно. Пакетируем только тишину.
            if on or self._incident or any(s[1] <= self._k < s[2] for s in self._aff):
                k_next = self._k + 1
            free = self.live.float()
            inputs = set()
            for e in on:
                r, start, phase, stream = e.row, e.start, e.wave, e.stream
                # Адрес без входной фазы только разворачивает MC. Подмешивание
                # фазы целого в H второй раз возбуждало начало той же фразы.
                if phase is None and r in self._spectral:
                    free[r] = 0
                    if start == self._k:
                        echo.start(self, r)
                    continue
                inputs.add(r)
                if start == self._k and self._key_at[r].startswith(_AREAS[WORD]):
                    echo.onset(self, stream, r)
            ordered = sorted(inputs)
            ci = torch.as_tensor(ordered, dtype=torch.int64, device=dev)
            if ci.numel():
                free[ci] = 0
            # У свёртки есть момент в истории, но нет второго внешнего тока.
            # Вход и свободная подача используют одну проводимость.
            Zs = self.Z[ci] * self._geo.drive[ci, None] if ci.numel() else self.Z[:0]
            # У внешнего вида уже есть контакт. Не подаём его второй раз на весь объём.
            local = {e.row for e in on if e.derived or
                     (not e.dream and self._key_at[e.row].startswith(_AREAS[THING]))}
            forced = Zs[[r not in local for r in ordered]] if local else Zs
            starts = {e.row for e in on if e.start == self._k and not e.continued}
            if ci.numel() > 0:
                new = torch.as_tensor([r in starts for r in ordered],
                                      dtype=torch.float32, device=dev) * self._heft(ci)
            else:
                new = torch.zeros(0, device=dev)
            aff = torch.zeros(self.Z.shape[0], dtype=torch.float32, device=dev)
            body, elastic = {}, set()
            for r, k0, k1, spring, s_val in self._aff:
                if k0 <= self._k < k1:
                    body[r] = min(float(np.sqrt(self.n)), body.get(r, 0.0) + s_val)
                    if spring:
                        elastic.add(r)
            skin_rows = None
            if body:
                skin_rows = torch.as_tensor(list(body), dtype=torch.long, device=dev)
                aff[skin_rows] = torch.as_tensor(list(body.values()), dtype=aff.dtype, device=dev)
            k_seg, lit, fronts = self._k, [], []
            for s_ev in self._src:
                if s_ev[2] == k_seg:
                    holds[s_ev[0]] = True
            for k in range(k_seg, k_next):
                if self._motor_at is not None:
                    self._drive_until((k + 1) * GRAIN_S)
                old = self.H
                self.medium.field = self._propagate()
                # Погашение относится только к фронту, который сейчас ушёл.
                self._matched = self._motion_unmet = None
                if self._motor_at is None:
                    self._motion_current = self._motion_load = self._motor_front = self._motor_flux = None
                if self._pending is not None:
                    self._dissipate(pressure)
                if k == k_seg:
                    self._forecast, receptors = self._together(on, body, elastic)
                    if self._front is None:
                        timewaves.relax_imprint(self._imprint, (k_next - k_seg) * GRAIN_S / TAU_S)
                if m > 0:
                    code = self._step_grain(ci, forced, free, aff, new, pressure)
                    lit.append(code)
                    holds[:m] &= self.x[:m] > 0.0
                else:
                    lit.append(torch.zeros(0, dtype=torch.int8, device=dev))
                self.medium.record(old, self.H)
                if with_activity:
                    # _propagate allocates the next field. Hold this one only
                    # until the reader has seen the end of this packet.
                    fronts.append(self.H)
            self._k = k_next
            if m > 0:
                if self._forecast is not None and ci.numel():
                    self._forecast = self._clamp_wave(self._forecast, Zs, 0.0)
                self._instar(on)
                codes = torch.stack(lit).cpu().numpy()
                for i, row in enumerate(codes):
                    indices = np.flatnonzero(row if with_activity else row > 0)
                    event = (k_seg + i + 1) * GRAIN_S, [(self._key_at[j], int(row[j])) for j in indices]
                    out.append((*event, fronts[i]) if with_activity else event)
            elif with_activity:
                out.extend(((k + 1) * GRAIN_S, [], field) for k, field in enumerate(fronts, k_seg))
            echo.observe(self, on, receptors, skin_rows, free)
            self._incident.clear()
            h = holds.cpu().numpy()
            self._src = [s for s in self._src if s[2] >= self._k or h[s[0]]]
            self._aff = [s for s in self._aff if s[2] > self._k]
            self._light = [s for s in self._light if s[2] > self._k]
            if self._light_hops:
                self._light_hops = {e.wave: self._light_hops[e.wave] for e in self._light
                                    if e.start == self._k and e.wave in self._light_hops}
            if self._k % AGE_GRAINS == 0:
                self._sweep()
                self._age(AGE_GRAINS * GRAIN_S)
            self._flow()
        return out

    # ── L11 лестница сосудов прямо на связях 10D кристалла (0 матриц M×M!) ──
    def _ladder(self, dt: float):
        torch, dev = torch_device()
        C = 2.0 ** np.arange(LADDER)
        g = 4.0 ** -np.arange(LADDER) / TAU_PTP_S
        M = np.diag(-(g + np.concatenate([[0.0], g[:-1]])) / C)
        M += np.diag(g[:-1] / C[1:], -1) + np.diag(g[:-1] / C[:-1], 1)
        return torch.linalg.matrix_exp(torch.as_tensor(M * float(dt))).to(device=dev, dtype=torch.float32)

    def _age(self, dt: float) -> None:
        """Один закон переноса во время бодрствования и сна."""
        self._att_sharp = 3. + (self._att_sharp - 3.) * FATIGUE_KEEP ** (dt / MOMENT_S)
        phi = self._ladder(dt)
        self._refresh(phi)
        keep_water = float((self._capacity @ phi[:, 0]).clamp(0.0, 1.0))
        self.place_wt.mul_(keep_water)
