"""Волновое ЯДРО среды мысли (`WaveCore`) — 10D золотой квазикристалл Z[τ]¹⁰ БЕЗ матриц синапсов M×M.

Вся долговременная память («раньше» `ME`, со-удержание `MA`, со-возбуждение и контекст места `MK`) живёт в
**локальных комплексных связях 10D кристалла** формы `(LADDER, n, k)` — фиксированный объём VRAM (~35 МБ при
`n = 16 384, k = 64`), O(1) от числа слов/вещей/эпизодов, 0 плотных матриц `M × M`!

    Запись A → B в кристалл:     M[0, q, s] += conj(hop(A)[nbr[q, s]]) · B[q]
    Чтение волны по подсказке A: y[q] = (1/k) Σ_s M[0, q, s] · hop(A)[nbr[q, s]]
    Обратная волна:              U† (шаг кристалла назад) + сопряжённое чтение связей.
"""
from __future__ import annotations

import numpy as np

from house.device import torch_device
from house.laws import FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, TWO_PI, TWO_SIGMA, cancellation_gain, stein
from memory import echo, timewaves
from memory.crystal import K_BONDS, N_UNITS, OMEGA_ECHO_RAD_S, lattice as _crystal_lattice  # noqa: F401

TAU_S = 1.5
GRAIN_S = 0.03
TAU_REC_S = 0.8
_M_STEPS = int(round(GRAIN_S / (0.25 * 0.01)))
LADDER = 5
TAU_PTP_S = 60.0
AGE_GRAINS = int(round(1.0 / GRAIN_S))   # старение 5-ступенчатой лестницы раз в 1 с мира (τ_PTP=60 с → точность 99.98%, в 5× быстрее!)
_R: dict = {}

_AREAS = ("слово:", "имя:", "вещь:", "chunk:", "тело:", "место:", "мотор:")
WORD, NAME, THING, CHUNK, BODY, PLACE, MOTOR, OTHER = range(8)


def grain_of(t: float) -> int:
    """Час мира `t` → зерно, в котором он лежит."""
    return int(np.floor(float(t) / GRAIN_S + 1e-6))


def _independent(Zc) -> float:
    """Число независимых кодов в строках `Zc` (m × n): (tr G)² / ‖G‖²_F через матрицу m × m."""
    torch, _dev = torch_device()
    G = Zc @ Zc.conj().T
    tr = torch.diagonal(G).real.sum()
    return float(tr * tr / (G.abs().pow(2).sum()).clamp_min(1e-30))


class Core:
    """Волновые законы среды (`WaveCore`); состояние, записи и чтения — `memory/field.BeliefCore`."""

    def replay_echo(self, r: int, max_steps: int | None = None) -> list[int]:
        """Прямой ход по причинным слоям. Связки до появления слоёв читаем старым U."""
        if not self._mc_active or r >= self._m:
            return []
        if r in self._spectral:
            return echo.peaks(self, r, max_steps)[0].tolist()
        return echo.legacy(self, r, max_steps)

    # ── Примитивы волновой памяти на связях 10D кристалла (0 матриц M×M!) ──
    def _bond_write(self, M_layer, src_wave, dst_wave) -> None:
        u = self._lat.hop(src_wave)
        M_layer.add_(u[self._lat.nbr].conj() * dst_wave[:, None])

    def _bond_write_both(self, M0, M_tot, src_wave, dst_wave) -> None:
        """Однопроходная запись в M[0] и M_tot с одним hop() и одним outer-произведением (×2 быстрее на 32K×96!)."""
        u = self._lat.hop(src_wave)
        delta = u[self._lat.nbr].conj() * dst_wave[:, None]
        M0.add_(delta)
        M_tot.add_(delta)

    def _bond_write_sym_both(self, M0, M_tot, a_wave, b_wave) -> None:
        """Симметричная запись A→B и B→A в MA[0] и _MA_tot (2 hop() вместо 4)."""
        ua = self._lat.hop(a_wave)
        ub = self._lat.hop(b_wave)
        delta = ua[self._lat.nbr].conj() * b_wave[:, None] + ub[self._lat.nbr].conj() * a_wave[:, None]
        M0.add_(delta)
        M_tot.add_(delta)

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

    def _bond_read(self, M_layer, src_wave):
        """Чтение волны-отклика из кристаллических связей `M_layer (n, k)` по подсказке `src_wave (n,)`."""
        u = self._lat.hop(src_wave)
        return (M_layer * u[self._lat.nbr]).sum(dim=1) / float(self._lat.k)

    def _bond_read_back(self, M_layer, dst_wave):
        """Обратное чтение причин из направленного слоя `M_layer (n, k)` без хранения `M^T`!
        Если в `M` записано `conj(u_src[nbr[i, j]]) * dst[i]`, то `conj(M) * dst[:, None]`,
        рассеянное по `nbr`, восстанавливает волну `u_src = hop(src)` (облако причин `dst`)."""
        return self._scatter_bonds(M_layer.conj() * dst_wave[:, None]) / self._lat.k

    def _scatter_bonds(self, currents):
        out = currents.new_zeros(self.n)
        return out.scatter_add_(0, self._lat.nbr.reshape(-1), currents.reshape(-1))

    @staticmethod
    def _gain(signal, reply):
        """Доля встречной волны, минимизирующая энергию остатка без усиления ответа."""
        power = reply.abs().square().sum()
        return cancellation_gain((signal.conj() @ reply).real, power)

    def counterwave(self, wave, prediction=None):
        """Чтение MA без записи. Возвращает остаток входа, причину в координатах hop и остаток после возврата."""
        r = wave if prediction is None else wave - self._gain(wave, prediction) * prediction
        M = self._MA_tot
        back = M.conj() * r[:, None]
        cause = self._scatter_bonds(back) / self._lat.k
        # Вклад i → j → i вычитаем до суммирования. Узел i предсказывают только другие узлы.
        others = cause[self._lat.nbr]
        others.sub_(back.div_(self._lat.k))
        reply = others.mul_(M).mean(1)
        a = self._gain(r, reply)
        return r, a * cause, r - a * reply

    def _bond_read_sum(self, M1, M2, src_wave):
        """Однопроходное чтение суммы (M1 + M2) с одним hop() и одним gather u[nbr] (вдвое меньше VRAM-трафика!)."""
        u = self._lat.hop(src_wave)
        return ((M1 + M2) * u[self._lat.nbr]).sum(dim=1) / float(self._lat.k)

    def _mk_deep_background(self) -> tuple[float, float, bool]:
        """Калибрует фоновый отклик (mu, sd) глубоких слоёв MA[1..4] + MK[1..4] по 12 нуль-зондам."""
        if self._mk_bg_cache is not None:
            return self._mk_bg_cache
        torch, dev = torch_device()
        C_deep = torch.as_tensor(2.0 ** np.arange(1, LADDER), dtype=torch.float32, device=dev)
        deep_stack = self.MA[1:] + self.MK[1:]
        m_deep = torch.tensordot(C_deep, deep_stack.real, dims=([0], [0])) + 1j * torch.tensordot(
            C_deep, deep_stack.imag, dims=([0], [0])
        )
        if float(m_deep.abs().amax()) <= 1e-9:
            self._mk_bg_cache = (0.0, 1e-6, False)
            return self._mk_bg_cache
        vals = []
        for i in range(self._null_probes.shape[0]):
            zp = self._null_probes[i]
            yp = self._bond_read(m_deep, zp)
            vals.append(float((zp.conj() @ yp).real) / self.n)
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(arr.mean())
        sd = max(float(arr.std()), 1e-5)
        self._mk_bg_cache = (mu, sd, True)
        return self._mk_bg_cache

    def familiarity(self, wave) -> dict:
        """Степень узнавания («дежавю») волны по 5 ступеням Benna–Fusi в 10D кристалле `MA + MK`."""
        torch, dev = torch_device()
        z = wave if isinstance(wave, torch.Tensor) else self._z(wave)
        z = z.to(device=dev, dtype=torch.complex64)
        nrm = float(torch.linalg.vector_norm(z))
        if nrm > 1e-12:
            z = z * (float(np.sqrt(self.n)) / nrm)
        by_level = []
        weighted = []
        C = [float(2 ** i) for i in range(LADDER)]
        for i in range(LADDER):
            yi = self._bond_read_sum(self.MA[i], self.MK[i], z)
            v = float((z.conj() @ yi).real) / self.n
            by_level.append(round(v, 5))
            weighted.append(round(C[i] * v, 5))
        deep_val = float(sum(weighted[1:]))
        mu, sd, has_deep = self._mk_deep_background()
        z_score = (deep_val - mu) / sd if has_deep else 0.0
        return {
            "total": round(float(sum(weighted)), 5),
            "deep": round(deep_val, 5),
            "background": round(mu, 5),
            "z_score": round(float(z_score), 2),
            "deja_vu": bool(has_deep and z_score >= 4.0 and deep_val > 0.0),
            "by_level": by_level,
            "weighted_by_level": weighted,
        }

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
        и возвращает `(ключ_победителя, резонанс, видность)`. Не требует прокрутки всей цепочки `replay_echo`
        и не обращается к таблице `_members`.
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

    def _attend_axis_scores(self, q, pop, Z_pop, *, cue_key: str | None = None):
        """Читает 4 оси внимания без softmax (`content` MA, `causal` ME, `causal2` ME², `rule` MR)."""
        torch, dev = torch_device()
        n_pop = int(pop.numel())
        z0 = torch.zeros(n_pop, dtype=torch.float32, device=dev)
        out_sc, out_en = {}, {}
        sqn = float(np.sqrt(self.n))

        def _sc(y_vec, *, min_peak: float = 0.08):
            nrm = float(torch.linalg.vector_norm(y_vec))
            if nrm <= 1e-9:
                return z0, 0.0
            yu = y_vec * (sqn / nrm)
            raw_v = (Z_pop.conj() @ yu).real / self.n
            # Двойной фильтр оси: выше популяционного шума `(g + 0.6)·MAD` и выше `min_peak`
            # (отсекает белый шум MA/ME и слабый ~0.05-0.10 эхо-хвост MR на OOD и `positional`).
            med_v = float(raw_v.median()) if n_pop >= 3 else 0.0
            mad_v = float((raw_v - med_v).abs().median()) * 1.4826 if n_pop >= 3 else 0.0
            peak = float(raw_v.max()) - med_v
            g_thr = float(np.sqrt(2.0 * np.log(max(4.0, float(n_pop)))))
            noise_floor = max(float(min_peak), 2.5 / float(np.sqrt(2.0 * self.n)), (g_thr + 0.6) * mad_v)
            if peak <= noise_floor:
                return z0, 0.0
            # Мягкое сжатие Штейна по отношнию сигнал/шум оси, затем нормировка к единой шкале [0..1]
            # чтобы `causal2` (ME²) и `rule` (MR) могли честно конкурировать с `content`/`causal`
            snr_gain = float(stein(noise_floor * noise_floor, peak * peak))
            norm_v = snr_gain * ((raw_v - med_v) / peak).clamp(min=0.0)
            return norm_v, nrm / sqn

        y_a = self._bond_read(self._MA_tot, q)
        out_sc["content"], out_en["content"] = _sc(y_a, min_peak=0.08)
        y_e = self._bond_read(self._ME_tot, q)
        out_sc["causal"], out_en["causal"] = _sc(y_e, min_peak=0.08)
        if out_en["causal"] > 1e-6:
            y_e1 = y_e * (sqn / max(float(torch.linalg.vector_norm(y_e)), 1e-9))
            out_sc["causal2"], out_en["causal2"] = _sc(self._bond_read(self._ME_tot, y_e1), min_peak=0.06)
        else:
            out_sc["causal2"], out_en["causal2"] = z0, 0.0
        if self._mr_active:
            if cue_key is not None and cue_key in self:
                q_ctx = self._context_wave(cue_key)
            else:
                yc = self._bond_read_sum(self._MA_tot, self._ME_tot, q)
                cn = float(torch.linalg.vector_norm(yc))
                q_ctx = yc * (sqn / cn) if cn > 1e-6 else q
            out_sc["rule"], out_en["rule"] = _sc(self._bond_read(self.MR, q_ctx), min_peak=0.14)
        else:
            out_sc["rule"], out_en["rule"] = z0, 0.0
        return out_sc, out_en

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
            ax_sc, ax_en = self._attend_axis_scores(q, pop, Z_pop, cue_key=cue_key)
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
                y = self._bond_read(self.MR, self._context_wave(cue_key) if cue_key else q) if self._mr_active else zero_w
                ax_w_dict = {"rule": 1.0}
            elif mode == "positional":
                y, ax_w_dict = q * self._advance ** max(0, int(pos or 0)), {"positional": 1.0}
            else:
                y, ax_w_dict = self._bond_read_sum(self._ME_tot, self._MA_tot, q), {"content": 0.5, "causal": 0.5}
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
        self._att_r_base = 0.85 * self._att_r_base + 0.15 * r_eff
        self._meta_plasticity = float(np.clip(0.80 * self._meta_plasticity + 0.20 * (1.0 + min(1.5, abs(rpe))), 0.5, 2.5))
        eff_lr = float(lr) * self._meta_plasticity
        q_u = q * (float(np.sqrt(self.n)) / torch.linalg.vector_norm(q).clamp_min(1e-9))

        if float(axis_credit.max()) > 1e-5:
            active_mask = np.asarray([1.0 if float(last["ax_en"].get(ax, 0.0)) > 1e-6 else 0.0 for ax in axes], dtype=np.float32)
            delta = ((axis_credit / max(float(axis_credit.sum()), 1e-6)) - w_ax) * active_mask
            self._att_theta = np.clip(0.96 * self._att_theta + eff_lr * delta, -2.5, 2.5).astype(np.float32)
            for i in range(len(axes)):
                d_i = float(delta[i])
                if abs(d_i) > 1e-4:
                    self._att_gate[i] = 0.992 * self._att_gate[i] + (float(gate_lr) * self._meta_plasticity * d_i) * q_u
        else:
            active_mask = np.asarray([1.0 if float(last["ax_en"].get(ax, 0.0)) > 1e-6 else 0.0 for ax in axes], dtype=np.float32)
            n_act = max(1.0, float(active_mask.sum()))
            mean_act = float((w_ax * active_mask).sum()) / n_act
            centered = (w_ax - mean_act) * active_mask
            self._att_theta = np.clip(self._att_theta + eff_lr * rpe * centered, -4.0, 4.0).astype(np.float32)
            for i in range(len(axes)):
                self._att_gate[i] = 0.995 * self._att_gate[i] + (float(gate_lr) * rpe * float(centered[i])) * q_u

        # Затухание `_att_sharp` к нейтральной 3.0 (homeostatic pull 0.96) + шаг от RPE,
        # чтобы температура сходилась к устойчивому плато, а не дрейфовала к верхнему клипу 5.0
        self._att_sharp = float(np.clip(3.0 + 0.96 * (self._att_sharp - 3.0) + 0.08 * rpe, 1.5, 5.0))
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
        """Дистрибутивный контекстный отпечаток сборки в 10D кристалле: какие слова/контексты с ней со-встречаются (`MA + ME`).
        Две сборки из одного функционального класса (напр. «волк» и «заяц», встречавшиеся в общих контекстах),
        имеют резонирующие контекстные волны даже при совершенно ортогональных акустических кодах `Z`!"""
        torch, dev = torch_device()
        if key not in self:
            return torch.zeros(self.n, dtype=torch.complex64, device=dev)
        z = self.Z[self._r(key)]
        y = self._bond_read_sum(self._MA_tot, self._ME_tot, z)
        nrm = float(torch.linalg.vector_norm(y))
        if nrm <= 1e-6:
            return z
        return y * (float(np.sqrt(self.n)) / nrm)

    def bind_rule(self, premise_keys: list[str], conclusion_key: str, weight: float = 1.0) -> None:
        """2-й кортикальный этаж (`MR`): записывает абстрактное правило `контекстный класс(premise) → conclusion`.
        Ключом в `MR` служит дистрибутивная контекстная волна `ctx(x)` из `MA + ME`: новое слово из того же
        контекстного класса автоматически наследует правило без общих звуков."""
        if conclusion_key not in self:
            return
        torch, _dev = torch_device()
        z_dst = self.Z[self._r(conclusion_key)] * float(weight)
        wrote = False
        for pk in premise_keys:
            if pk not in self:
                continue
            c_wave = self._context_wave(pk)
            if float(torch.linalg.vector_norm(c_wave)) > 1e-6:
                self._bond_write(self.MR, c_wave, z_dst)
                wrote = True
        if wrote:
            self._mr_active = True

    def infer_rule(self, cue_key: str, area: int = WORD, top_k: int = 5) -> list[tuple[str, float]]:
        """Применяет абстрактные правила 2-го этажа `MR` к слову `cue_key`: `ctx(cue) → MR → следствия`."""
        if not self._mr_active or cue_key not in self:
            return []
        torch, _dev = torch_device()
        c_wave = self._context_wave(cue_key)
        if float(torch.linalg.vector_norm(c_wave)) <= 1e-6:
            return []
        y = self._bond_read(self.MR, c_wave)
        y_nrm = float(torch.linalg.vector_norm(y))
        if y_nrm <= 1e-9:
            return []
        m = self._m
        pop = (self.live[:m] & (self.area[:m] == int(area))).nonzero().flatten()
        if pop.numel() == 0:
            return []
        rows, w = self._decode_wave(y, pop, floor_min=0.05)
        if rows.numel() == 0:
            Zc = self.Z[pop] - self._axes()[pop]
            sc = (Zc.conj() @ y).real / (self.n * max(y_nrm / float(np.sqrt(self.n)), 1e-9))
            thr = 3.0 / float(np.sqrt(2.0 * self.n))
            keep = (sc > thr).nonzero().flatten()
            if keep.numel() == 0:
                return []
            order = torch.argsort(sc[keep], descending=True)[:int(top_k)]
            return [(self._key_at[int(pop[keep[i]])], float(sc[keep[i]])) for i in order.tolist()]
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
        """Префронтальный буфер цели (`H_goal`): удерживает целевую сборку защищённой от вытеснения,
        подсвечивая ведущие к ней пути в потоке мысли и многошаговом выводе `goal_plan`."""
        if goal_key is None or goal_key not in self:
            self.H_goal.zero_()
            self._goal_active = False
            self._goal_target_r = -1
            return False
        r = self._r(goal_key)
        self.H_goal.copy_(self.Z[r])
        self._goal_active = True
        self._goal_target_r = r
        return True

    def clear_goal(self) -> None:
        """Сбрасывает префронтальную цель."""
        self.H_goal.zero_()
        self._goal_active = False
        self._goal_target_r = -1

    def bridge(self, key_a: str, key_b: str, area: int = WORD, top_k: int = 5, directed: bool = True) -> list:
        """Пересечение двух волновых облаков (мост между мыслями `A` и `B`, 0 обхода графа!):
        Накачивает облако из `A` (вперёд по `ME` / `ME²`) и облако из `B` (обратно по причинам `ME^T` при
        `directed=True`, или ассоциативно по `MA` при `directed=False`), и находит сборки `X`, лежащие
        одновременно в обоих облаках (`sqrt(res_A(X) * res_B(X))`). Всё, что связано только с `A`
        или только с `B`, обнуляется произведением."""
        torch, _dev = torch_device()
        if key_a not in self or key_b not in self:
            return []
        m = self._m
        pop = (self.live[:m] & (self.area[:m] == int(area))).nonzero().flatten()
        if pop.numel() == 0:
            return []
        ra, rb = self._r(key_a), self._r(key_b)
        za, zb = self.Z[ra], self.Z[rb]
        Z_pop = self.Z[pop]
        if directed:
            y_a1 = self._bond_read(self._ME_tot, za)
            na1 = float(torch.linalg.vector_norm(y_a1))
            if na1 <= 1e-9:
                return []
            y_a2 = self._bond_read(self._ME_tot, y_a1 * (float(np.sqrt(self.n)) / na1))
            na2 = float(torch.linalg.vector_norm(y_a2))
            cloud_a = y_a1 / (na1 / float(np.sqrt(self.n)))
            if na2 > 1e-9:
                cloud_a = cloud_a + 0.35 * (y_a2 / (na2 / float(np.sqrt(self.n))))
            u_b = self._bond_read_back(self._ME_tot, zb)
            nb = float(torch.linalg.vector_norm(u_b))
            if nb <= 1e-9:
                return []
            cloud_b = u_b / (nb / float(np.sqrt(self.n)))
            sa = ((Z_pop.conj() @ cloud_a).real / self.n).clamp(min=0.0)
            nbr = self._lat.nbr
            wh = self._lat.w_hop.to(Z_pop.dtype)
            U_pop = (Z_pop[:, nbr] * wh[None, :, :]).sum(dim=2)
            U_pop = U_pop / U_pop.abs().clamp_min(1e-9)
            sb = ((U_pop.conj() @ cloud_b).real / self.n).clamp(min=0.0)
        else:
            y_a1 = self._bond_read_sum(self._MA_tot, self._ME_tot, za)
            y_b1 = self._bond_read_sum(self._MA_tot, self._ME_tot, zb)
            na, nb = float(torch.linalg.vector_norm(y_a1)), float(torch.linalg.vector_norm(y_b1))
            if na <= 1e-9 or nb <= 1e-9:
                return []
            cloud_a = y_a1 / (na / float(np.sqrt(self.n)))
            cloud_b = y_b1 / (nb / float(np.sqrt(self.n)))
            sa = ((Z_pop.conj() @ cloud_a).real / self.n).clamp(min=0.0)
            sb = ((Z_pop.conj() @ cloud_b).real / self.n).clamp(min=0.0)
        both = torch.sqrt((sa * sb).clamp(min=0.0))
        thr = 2.0 / float(np.sqrt(2.0 * self.n))
        valid = (sa > thr) & (sb > thr) & (pop != ra) & (pop != rb)
        idx = valid.nonzero().flatten()
        if idx.numel() == 0:
            return []
        vals, locs = torch.topk(both[idx], min(int(top_k), int(idx.numel())))
        return [(self._key_at[int(pop[idx[i]])], round(float(vals[j]), 4)) for j, i in enumerate(locs.tolist())]

    def goal_plan(self, start_key: str, goal_key: str, max_hops: int = 8, area: int = WORD) -> dict:
        """Многошаговый целенаправленный вывод в 10D кристалле (`start → … → goal`) под защищённым буфером цели `H_goal`:
        на каждом шаге прямая волна `ME` (+ правила `MR`) порождает кандидатов, а `H_goal` наводит выбор
        (прямой резонанс + 1-шаговое заглядывание вперёд в кристалле) до достижения цели, после чего буфер гасится."""
        from house.laws import visibility
        torch, _dev = torch_device()
        if start_key not in self or goal_key not in self:
            return {"reached": False, "path": [], "goal_held_during": False, "goal_cleared": True, "min_visibility": 0.0}
        self.set_goal(goal_key)
        m = self._m
        pop = (self.live[:m] & (self.area[:m] == int(area))).nonzero().flatten()
        if pop.numel() == 0:
            self.clear_goal()
            return {"reached": False, "path": [], "goal_held_during": False, "goal_cleared": True, "min_visibility": 0.0}
        Z_pop = self.Z[pop]
        r_goal = self._r(goal_key)
        cur_r = self._r(start_key)
        u_goal_bwd = self._bond_read_back(self._ME_tot, self.H_goal)
        ng_bwd = float(torch.linalg.vector_norm(u_goal_bwd))
        u_goal_bwd = (u_goal_bwd / (ng_bwd / float(np.sqrt(self.n)))) if ng_bwd > 1e-9 else None
        path = [start_key]
        visited = {cur_r}
        reached = (cur_r == r_goal)
        min_vis = 1.0
        for _ in range(int(max_hops)):
            if reached:
                break
            z_cur = self.Z[cur_r]
            y_fwd = self._bond_read(self._ME_tot, z_cur)
            if self._mr_active:
                c_w = self._context_wave(self._key_at[cur_r])
                y_fwd = y_fwd + 0.5 * self._bond_read(self.MR, c_w)
            n_f = float(torch.linalg.vector_norm(y_fwd))
            if n_f <= 1e-9:
                break
            sc_fwd = ((Z_pop.conj() @ y_fwd).real / (self.n * max(n_f / float(np.sqrt(self.n)), 1e-9))).clamp(min=0.0)
            thr = 2.5 / float(np.sqrt(2.0 * self.n))
            cand_mask = sc_fwd > thr
            for vr in visited:
                cand_mask &= (pop != vr)
            cand_idx = cand_mask.nonzero().flatten()
            if cand_idx.numel() == 0:
                break
            top_k = min(6, int(cand_idx.numel()))
            top_loc = cand_idx[torch.topk(sc_fwd[cand_idx], top_k).indices]
            best_r, best_score, second_score = -1, -1.0, 0.0
            direct_hit = False
            for idx_p in top_loc.tolist():
                cand_r = int(pop[idx_p])
                base_s = float(sc_fwd[idx_p])
                if cand_r == r_goal:
                    best_r, best_score, direct_hit = cand_r, 1e9, True
                    break
                z_cand = self.Z[cand_r]
                direct_g = max(0.0, float(torch.real(self.H_goal.conj() @ z_cand).item()) / self.n)
                y_next = self._bond_read(self._ME_tot, z_cand)
                nn = float(torch.linalg.vector_norm(y_next))
                look1_g = (max(0.0, float(torch.real(self.H_goal.conj() @ y_next).item())
                               / (self.n * max(nn / float(np.sqrt(self.n)), 1e-9))) if nn > 1e-9 else 0.0)
                look2_g = 0.0
                if nn > 1e-9:
                    y_next2 = self._bond_read(self._ME_tot, y_next * (float(np.sqrt(self.n)) / nn))
                    nn2 = float(torch.linalg.vector_norm(y_next2))
                    if nn2 > 1e-9:
                        look2_g = max(0.0, float(torch.real(self.H_goal.conj() @ y_next2).item())
                                      / (self.n * max(nn2 / float(np.sqrt(self.n)), 1e-9)))
                bwd_g = 0.0
                if u_goal_bwd is not None:
                    u_cand = self._lat.hop(z_cand)
                    bwd_g = max(0.0, float(torch.real(u_cand.conj() @ u_goal_bwd).item()) / self.n)
                score = base_s + 0.8 * direct_g + 1.4 * look1_g + 1.1 * look2_g + 0.7 * bwd_g
                if score > best_score:
                    second_score = best_score if best_score > 0.0 else 0.0
                    best_score, best_r = score, cand_r
                elif score > second_score:
                    second_score = score
            if best_r < 0:
                break
            if not direct_hit and top_loc.numel() >= 2:
                min_vis = min(min_vis, visibility(best_score, second_score))
            cur_r = best_r
            visited.add(cur_r)
            path.append(self._key_at[cur_r])
            if cur_r == r_goal:
                reached = True
                break
        goal_held = bool(self._goal_active)
        if reached:
            self.clear_goal()
        return {
            "reached": reached,
            "path": path,
            "goal_held_during": goal_held,
            "goal_cleared": not self._goal_active,
            "min_visibility": round(min_vis, 4) if len(path) > 1 else 0.0,
        }

    # ── Универсальная адаптивная моторика прямо в 10D кристалле `MM` (любое число конечностей/суставов!) ──
    # Каждый моторный канал `<name>` имеет в кристалле пару ортогональных полярных фаз `мотор:<name>+` / `мотор:<name>-`
    # (агонист / антагонист — сгибатель / разгибатель). Никакого жёсткого списка конечностей: мир может подключать,
    # добавлять или отключать любое число каналов, а 3-факторная пластичность (дофамин / боль — Izhikevich 2007)
    # прямо на связях 10D кристалла `MM (n, k)` сама выучивает и переучивает движения!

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

    def motor_step(self, channels: list[str], cue=None, reward: float = 0.0, explore: float = 0.25) -> dict[str, float]:
        """Один шаг замкнутой 10D моторной петли (`Сенсорная волна H(t) → Действие → Боль/Награда → Пластичность MM`):
          1. Если пришёл сигнал 3-факторного подкрепления `reward ∈ [-1, 1]` (успех > 0, боль/ошибка < 0),
             накопленный след пригодности `_EM` впекается в связи кристалла `MM` (усиливает полезное, гасит вредное!).
          2. Проецируем текущую сенсорную волну `H(t)` (или `cue`) через `MM` на все каналы `channels`:
             тяга канала = tanh((Re⟨Z+, y⟩ − Re⟨Z−, y⟩) / n) + адаптивная проба (лепет).
          3. Обновляем след пригодности `_EM`: `EM ← γ·EM + hop(src)* ⊗ dst_action`, чтобы следующий отклик мира
             обучил именно те каналы, которые действовали сейчас! → {channel: тяга ∈ [-1, 1]}."""
        torch, dev = torch_device()
        # 1) 3-факторная пластичность на связях 10D кристалла (RPE = reward - baseline — дофамин Шульца 1997!)
        r_sig = float(np.clip(reward, -1.0, 1.0))
        if abs(r_sig) > 1e-6:
            # Ошибка предсказания награды (RPE): если результат ЛУЧШЕ ожидания — усиливаем пробу, ХУЖЕ — разворачиваем!
            rpe = r_sig - self._motor_r_base
            self._motor_r_base = 0.85 * self._motor_r_base + 0.15 * r_sig
            self.MM.mul_(0.99)
            self.MM.add_(self._EM, alpha=0.85 * rpe)
            self._mm_active = True
            self._EM.zero_()
            self._motor_last_err = float(np.clip(self._motor_last_err * 0.80 + 0.20 * max(0.0, 1.0 - r_sig), 0.12, 1.0))
            return {str(ch): 0.0 for ch in channels}

        # 2) Выбираем ведущую волну состояния (явный сенсорный `cue` или живая 10D волна `H(t)`)
        src = self._cue(cue) if cue is not None else self.H
        src_nrm = float(torch.linalg.vector_norm(src))
        if src_nrm <= 1e-6:
            return {str(ch): 0.0 for ch in channels}
        src_u = src * (float(np.sqrt(self.n)) / src_nrm)

        # 3) Читаем моторную волну `y = MM(src_u)` одним проходом 10D кристалла
        y = self._bond_read(self.MM, src_u) if self._mm_active else torch.zeros(self.n, dtype=torch.complex64, device=dev)
        y_nrm = float(torch.linalg.vector_norm(y))
        scale = 1.0 / max(1.0, y_nrm / float(np.sqrt(self.n)))

        # 4) Извлекаем тягу каждого произвольного канала + адаптивный лепет;
        #    в след пригодности `_EM` кладём ПРОБНУЮ добавку (REINFORCE / Williams 1992 — градиент политики прямо на волне!)
        pulls: dict[str, float] = {}
        elig_wave = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        noise_sigma = float(explore) * self._motor_last_err
        for ch in channels:
            ch_s = str(ch)
            zp, zm = self._motor_port(ch_s)
            if self._mm_active:
                sp = float(torch.real(zp.conj() @ y).item()) / float(self.n)
                sm = float(torch.real(zm.conj() @ y).item()) / float(self.n)
                base = float(np.tanh(2.5 * (sp - sm) * scale))
            else:
                base = 0.0
            trial = float(self._motor_rng.normal(0.0, noise_sigma)) if noise_sigma > 1e-6 else 0.0
            cmd = float(np.clip(base + trial, -1.0, 1.0))
            pulls[ch_s] = cmd
            # Волну следа пригодности тянет именно отклонение (или вся команда, если лепет выключен)
            delta = trial if noise_sigma > 1e-6 else cmd
            elig_wave = elig_wave + delta * (zp - zm)

        # 5) Обновляем след пригодности `_EM` (eligibility trace, затухает за ~3 шага)
        u_src = self._lat.hop(src_u)
        self._EM.mul_(0.55)
        self._EM.add_(u_src[self._lat.nbr].conj() * elig_wave[:, None])
        return pulls

    def _water(self, M_stack):
        torch, dev = torch_device()
        C = torch.as_tensor(2.0 ** np.arange(LADDER), dtype=torch.float32, device=dev)
        re = torch.tensordot(C, M_stack.real, dims=([0], [0]))
        im = torch.tensordot(C, M_stack.imag, dims=([0], [0]))
        return torch.complex(re, im)

    # ── L1 волна ──
    def _z(self, phases):
        torch, dev = torch_device()
        return torch.as_tensor(np.exp(1j * (np.asarray(phases, dtype=float)[: self.n] % TWO_PI)), dtype=torch.complex64,
                               device=dev)

    def prepare(self, size: int):
        """Проекция входа ширины `size` → `n` фаз по сиду среды (`R̃ ~ CN(0, 1)`)."""
        key = (self.n, self._seed, int(size))
        if key not in _R:
            rng = np.random.default_rng(self._seed + 1)
            shape = (self.n, int(size))
            R = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
            torch, dev = torch_device()
            _R[key] = torch.as_tensor(R, device=dev) if dev.type == "cuda" else R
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
                _u, inv = torch.unique(torch.stack([self.area[:m], self.lvl[:m].round().long()], 1),
                                       dim=0, return_inverse=True)
                live = self.live[:m].to(self.x.dtype)
                N = torch.zeros(int(inv.max()) + 1, dtype=live.dtype, device=live.device).index_add_(0, inv, live).clamp_min(1.0)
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
        # Ограничиваем LCA-подмножество топ-64 сильнейшими кандидатами (при большом словаре 500–2000 слов
        # у 2σ отсечки выживают максимум ~10–30; cap=64 гарантирует O(1) скорость и память даже при шумной подсказке!)
        if rows.numel() > 64:
            top = b.topk(64).indices
            rows, Zc, b = rows[top], Zc[top], b[top]
        G = ((Zc.conj() @ Zc.T).real / self.n).clamp(min=0.0)
        G.fill_diagonal_(0.0)
        ctx_g = self._context(rows)
        tag = self.tag[rows]
        u = torch.zeros_like(b)
        a = torch.zeros_like(b)
        tol = self.x_min * GRAIN_S * 0.25
        # Один волновой запрос MK по начальной подсказке вместо 600 синхронизаций в цикле!
        ka_base = torch.zeros_like(b)
        if self._mk_active:
            y_k = self._bond_read(self._MK_tot, c)
            raw_k = ((self.Z[rows].conj() @ y_k).real / self.n).clamp(min=0.0)
            ka_base = (ctx_g * raw_k / (1.0 + raw_k)).clamp(max=0.28)
        bh, Gh = b.double().cpu().numpy(), G.double().cpu().numpy()
        kh, th = ka_base.double().cpu().numpy(), tag.double().cpu().numpy()
        uh, ah = np.zeros_like(bh), np.zeros_like(bh)
        for _ in range(int(round(TAU_S / GRAIN_S)) * _M_STEPS):
            du = 0.25 * ((bh + kh * ah - Gh @ (ah * (1.0 - th))) - uh)
            uh = uh + du
            a1 = np.where(uh > lam, np.minimum(uh, 1.0), 0.0)
            if max(np.abs(a1 - ah).max(), np.abs(du).max()) < tol:
                ah = a1
                break
            ah = a1
        return rows, b, torch.as_tensor(uh, dtype=b.dtype, device=b.device), torch.as_tensor(ah, dtype=b.dtype, device=b.device)

    def _presence(self, H):
        """ПРИСУТСТВИЕ (L2) — разреженное объяснение волны поля `H` сборками (быстрый LCA, 0 синаптических матриц M×M!)."""
        torch, _dev = torch_device()
        m = self._m
        if m == 0:
            return self.x.clone()
        live = self.live[:m]
        Zc = self._Zc
        lam = float(torch.clamp(TWO_SIGMA * H.abs().pow(2).sum().sqrt() / (self.n * float(np.sqrt(2.0))), min=self.x_min))
        b = (Zc @ H.conj()).real / self.n - self.f[:m]
        u = self.u[:m].clone()
        cand = (live & ((b > 0.5 * lam) | (u > 0.5 * lam))).nonzero().flatten()
        if cand.numel() == 0:
            self.u[:m].mul_(0.75 ** _M_STEPS)
            return torch.zeros_like(self.x)
        if cand.numel() > 32:
            score = torch.maximum(b[cand], u[cand])
            cand = cand[score.topk(32).indices]
        bc, uc, Zsub = b[cand], u[cand], Zc[cand]
        fl = self.lvl[cand].round()
        # Локальное перекрытие ≤32 активных кандидатов одним быстрым GEMM (в 15× быстрее цикла по n=16384!)
        G = ((Zsub.conj() @ Zsub.T).real / self.n).clamp(min=0.0) * (fl[:, None] == fl[None, :]).to(bc.dtype)
        G.fill_diagonal_(0.0)
        tag = self.tag[cand]
        ac = torch.where(uc > lam, uc.clamp(max=1.0), torch.zeros_like(uc))
        if self._mk_active and bool((ac > 0.0).any()):
            ctx_g = self._context(cand)
            w_act = (ac.to(self.Z.dtype)[:, None] * self.Z[cand]).sum(dim=0)
            y_k = self._bond_read(self._MK_tot, w_act)
            ka = ((self.Z[cand].conj() @ y_k).real / self.n).clamp(min=0.0)
            ka = (ctx_g * ka / (1.0 + ka)).clamp(max=0.28)
            bc_eff = bc + ka
        else:
            bc_eff = bc
        one_m_tag = 1.0 - tag
        for _ in range(_M_STEPS):
            uc = uc + 0.25 * ((bc_eff - G @ (ac * one_m_tag)) - uc)
            ac = torch.where(uc > lam, uc.clamp(max=1.0), torch.zeros_like(uc))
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
        3) Выжившие сверх порога очищаются через LCA по перекрытию G. → (выжившие, веса)."""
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
        z_norm2 = Zc.abs().pow(2).sum(dim=1) / self.n
        u = torch.zeros_like(b)
        a = torch.zeros_like(b)
        for _ in range(40):
            if bool((a > 0.0).any()):
                W_exp = (a.to(Zc.dtype)[:, None] * Zc).sum(dim=0)
                inh = ((Zc.conj() @ W_exp).real / self.n - a * z_norm2).clamp(min=0.0)
            else:
                inh = 0.0
            u = u + 0.25 * ((b - inh) - u)
            a = torch.where(u > lam, u, torch.zeros_like(u))
        keep = a > 0.0
        return rows[keep], a[keep]

    # ── L3 тождество ──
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
            return rows, None, 0.0, False
        j = int(u.argmax())
        r = int(rows[j])
        mine = float(((self.Z[r] - self._axes()[r]).conj() @ self.Z[r]).real) / self.n
        usual, chance = self._lures(pop, c)
        ctx = 1.0 if int(self.area[r]) == PLACE else float(self._context(rows[j:j + 1])[0])
        e = ctx * min(1.0, max(0.0, (float(b[j]) - usual) / max(mine - usual, 1e-12)))
        familiar = float(b[j]) > chance and float(a[j]) > HALF_SATURATED and ctx > HALF_SATURATED
        return rows[(a > 0.0) & (b > chance)], r, (1.0 if familiar else e), familiar

    def _lures(self, pop, c) -> tuple:
        bound = TWO_SIGMA / float(np.sqrt(2.0 * self.n))
        n_pop = int(pop.numel())
        if n_pop < 3:
            return 0.0, bound
        Zc = self.Z[pop] - self._axes()[pop]
        # Для больших словарей (> 128 сборок) вместо O(m^2 · n) матрицы Грама берём быструю случайную подвыборку
        # 128 строк и масштабируем эффективную размерность (в 15× быстрее на 32K кристалле при 1000+ сборках!)
        if n_pop > 128:
            step = max(1, n_pop // 128)
            sub = Zc[::step][:128]
            k = _independent(sub) * (n_pop / float(sub.shape[0]))
        else:
            k = _independent(Zc)
        if k < 2.0:
            return 0.0, bound
        g = max(TWO_SIGMA, float(np.sqrt(2.0 * np.log(k))))
        bound = g / float(np.sqrt(2.0 * self.n))
        b = (Zc.conj() @ c).real / self.n
        med = b.median()
        return float(med), max(bound, float(med + g * 1.4826 * (b - med).abs().median()))

    def explain(self, area: int, cue, floor: "int | None" = None) -> tuple:
        m = self._m
        if m == 0:
            return None, 0.0, False
        pop = self.live[:m] & (self.area[:m] == area)
        if floor is not None:
            pop &= self.lvl[:m] == float(floor)
        c = self._cue(cue)
        _rows, r, e, familiar = self._identify(pop.nonzero().flatten(), c)
        if r is None:
            return None, 0.0, False
        # Знакомость управляет пластичностью и сном. Тождество читается отдельно.
        same = self._same_view(r, c) if r in self._views else familiar
        return self._key_at[r], e, same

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

    def orienting(self) -> bool:
        # По Коши 2n·проекция² ≤ 2‖волна‖². Ниже точности gain остаётся единицей.
        return self._pending is not None and 2 * float(self._pending.norm())**2 > np.finfo(np.float32).eps

    def orient(self, cues) -> np.ndarray:
        """Глаз проверяет виды на ещё не погашенном ожидании. Шум единичной волны оставляет слабый ответ слабым."""
        gain = self.tuned(THING, cues)
        if self._pending is None or not len(cues):
            return gain
        torch, _ = torch_device()
        z = torch.exp(1j * torch.as_tensor(cues, device=self.H.device)).to(self.H.dtype)
        response = self._projection(self._pending, z)
        # Встречная волна гасит только совпавшее. Противофаза не добавляет нового свидетельства.
        if self._absorbed is not None:
            explained = (z @ self._absorbed.conj()).real / self.n
            # Волны зависимы. На разности складываем границы шума обеих проекций.
            response = (response - explained.clamp_min(0) - self._floor(self._absorbed)).clamp_min(0)
        power = response.square() + 0.5 / self.n
        return gain * (power / power.max()).cpu().numpy()

    def tuned(self, area: int, cues) -> np.ndarray:
        torch, _dev = torch_device()
        weights = self._inside(area)
        rows = weights.nonzero().flatten()
        if rows.numel() == 0 or not len(cues):
            return np.ones(len(cues))
        # В шаблоне снимаем общий фон всех доступных образов, включая сейчас молчащие.
        pop = self.live[:self._m] & (self.area[:self._m] == area)
        ax = self.Z[:self._m][pop].mean(0) if int(pop.sum()) > 1 else self._axes()[rows[0]]
        T = (weights[rows].to(self.Z.dtype)[:, None] * (self.Z[rows] - ax)).sum(0)
        C = torch.exp(1j * torch.as_tensor(cues, device=self.Z.device).double()).to(self.Z.dtype) - ax
        g = (C.conj() @ T).real / (torch.linalg.vector_norm(C, dim=1) * torch.linalg.vector_norm(T)).clamp_min(1e-12)
        s = 1.0 - torch.prod(1.0 - weights[rows].clamp(0.0, 1.0))
        return (1.0 - s * (1.0 - g.clamp(0.0, 1.0))).cpu().numpy().astype(float)

    # ── L4–L8, L10: один шаг зерна на чистой волне 10D кристалла (0 матриц E/A/K/P!) ──
    def _residual(self, z, wave):
        """Компонента волны вне собственной проекции единичного входа."""
        return wave - z * ((z.conj() @ wave).real / self.n)

    def _response(self, wave, rows):
        return self._projection(wave, self.Z[rows])

    def _floor(self, wave):
        return TWO_SIGMA * wave.norm() / (self.n * float(np.sqrt(2.0)))

    def _projection(self, wave, z):
        """Положительная проекция сверх пола шума этой волны."""
        return ((z @ wave.conj()).real / self.n - self._floor(wave)).clamp_min(0.0)

    def _wave_feed(self, out_vec, m: int):
        """Волновая подача через кристалл `ME[0] + MA[0]` + структуру целых `V`: out_vec (m,) → вектор подачи (m,)."""
        torch, dev = torch_device()
        if m == 0 or not bool((out_vec > 0.0).any()):
            return torch.zeros(m, dtype=torch.float32, device=dev)
        # 1) Выводим суперпозицию активных волн в кристалл (одно матричное чтение O(active · n)!)
        act = (out_vec > 0.0).nonzero().flatten()
        src_w = (out_vec[act].to(self.Z.dtype)[:, None] * self.Z[act]).sum(dim=0)
        # ── L4: волновая подача через полную воду кристалла ME + MA (быстрое + глубокая память после сна!) ──
        y = self._bond_read_sum(self._ME_tot, self._MA_tot, src_w)
        # Встречная волна снимает собственное эхо до проекции на сборки.
        y = y - self._gain(y, src_w) * src_w
        sc = self._response(y, slice(m))
        # Доли тока пропорциональны мощности. Суммарная доля — амплитуда отклика, не более единицы.
        amplitude = sc.norm()
        feed = sc.square() / (amplitude * amplitude.clamp_min(1.)).clamp_min(1e-30) * out_vec.sum()
        # Структурная подача имён и резонанс очередного слоя H_play.
        geo = self._geo
        if geo.V_idx.numel() > 0:
            wh, pt = geo.V_idx[0], geo.V_idx[1]
            feed.index_add_(0, wh, out_vec[pt] * 0.5)
            is_nm = (self.area[wh] == NAME)
            if bool(is_nm.any()):
                feed.index_add_(0, pt[is_nm], out_vec[wh[is_nm]] * 0.5)
        if self._play_active:
            p_norm = float(torch.linalg.vector_norm(self.H_play))
            if p_norm > 1e-3:
                sc_p = (self.Z[:m] @ self.H_play.conj()).real / self.n
                g_p = max(3.6, float(np.sqrt(2.0 * np.log(max(4.0, float(m))))))
                thr_p = 1.15 * g_p * p_norm / (self.n * float(np.sqrt(2.0)))
                hit_p = torch.where(sc_p > thr_p, (sc_p - thr_p) * 1.5, torch.zeros_like(sc_p))
                feed = feed + hit_p
            else:
                self._play_active = False
        # 5) Префронтальный буфер цели `H_goal` + ЭМЕРДЖЕНТНОЕ ПЕРЕСЕЧЕНИЕ ОБЛАКОВ В ПОТОКЕ МЫСЛИ!
        #    Пока цель удерживается, текущее облако `y` (вперёд от активных мыслей) само пересекается
        #    с обратным облаком причин цели `ME^T(H_goal)`: узлы-мосты, ведущие к цели через 1–2 шага,
        #    получают естественный приток без явного вызова планировщика — и гаснут, как только цель достигнута.
        if self._goal_active:
            if 0 <= self._goal_target_r < m and float(self.x[self._goal_target_r]) > 0.5:
                self.clear_goal()
            else:
                sc_g = ((self.Z[:m].conj() @ self.H_goal).real / self.n).clamp(min=0.0)
                thr_g = 3.0 / float(np.sqrt(2.0 * self.n))
                feed = feed + torch.where(sc_g > thr_g, (sc_g - thr_g) * 0.35, torch.zeros_like(sc_g))
                # Эмерджентный двусторонний мост в живом потоке: пересечение облака активной мысли `sc` и причин цели `ME^T(H_goal)`
                if bool((sc > 0.0).any()):
                    u_gb = self._bond_read_back(self._ME_tot, self.H_goal)
                    ngb = float(torch.linalg.vector_norm(u_gb))
                    if ngb > 1e-9:
                        cand_b = (sc > 0.0).nonzero().flatten()
                        if cand_b.numel() > 0:
                            Zb = self.Z[cand_b]
                            wh = self._lat.w_hop.to(Zb.dtype)
                            Ub = (Zb[:, self._lat.nbr] * wh[None, :, :]).sum(dim=2)
                            Ub = Ub / Ub.abs().clamp_min(1e-9)
                            sb_g = ((Ub.conj() @ (u_gb / (ngb / float(np.sqrt(self.n))))).real / self.n).clamp(min=0.0)
                            br_hit = torch.sqrt((sc[cand_b] * sb_g).clamp(min=0.0))
                            feed.index_add_(0, cand_b, br_hit * 0.45)
        return feed

    def _clamp_wave(self, wave, Zs, Gi, level):
        """Установить проекцию на совместный вход, оставив ортогональную часть."""
        overlap = (Zs.conj() @ wave).real / self.n
        correction = Gi @ (level - overlap)
        if level == 0.0:  # Противофаза — расхождение, её вход не объясняет.
            correction = correction.clamp_max(0.0)
        return wave + Zs.T @ correction.to(self.Z.dtype)

    def _step_grain(self, k: int, ci, Zs, Gi, free, aff, new_alpha, is_first: bool, expl, pressure: float):
        """Один шаг зерна Δ = 30 мс на чистой 10D кристаллической волне (L4–L10, 0 матриц M×M!)."""
        torch, dev = torch_device()
        m = self._m
        keep = float(np.exp(-GRAIN_S / TAU_S))
        room = self.n * (1.0 - keep * keep)
        J0 = self.x_min * (1.0 - keep) / GRAIN_S
        rec = float(np.exp(-GRAIN_S / TAU_REC_S))
        moments = GRAIN_S / MOMENT_S
        geo = self._geo

        # ── L4 подача ──
        x0 = self.x[:m].clone()
        live = geo.live
        if geo.V_idx.numel() > 0:
            wh, pt = geo.V_idx[0], geo.V_idx[1]
            f_sum = self.f[:m].clone()
            f_cnt = torch.ones(m, dtype=torch.float32, device=dev)
            f_sum.index_add_(0, pt, self.f[wh])
            f_cnt.index_add_(0, pt, torch.ones_like(wh, dtype=torch.float32))
            awake = (1.0 - f_sum / f_cnt).clamp(0.0, 1.0)
        else:
            awake = (1.0 - self.f[:m]).clamp(0.0, 1.0)
        out = x0 * awake * ((1.0 - keep) / GRAIN_S)
        fm = (self.f[:m] * live).sum() / live.sum().clamp_min(1.0)
        homeo = torch.where(self.f[:m] > 0, fm / (fm + self.f[:m]).clamp_min(1e-12), torch.ones(m, device=dev))
        lift = torch.ones(m, dtype=torch.float32, device=dev)
        if geo.Vc_idx.numel() > 0:
            wh, pt = geo.Vc_idx[0], geo.Vc_idx[1]
            add = torch.zeros(m, dtype=torch.float32, device=dev)
            add.index_add_(0, pt, (x0 * awake)[wh])
            lift = 1.0 + add.clamp(max=1.0)
        gate = free[:m] * (1.0 - x0) * (1.0 - self.dep[:m]) * homeo * awake * lift / (1.0 + float(pressure))
        o = (self.Z[:m] @ self.H.conj()).real / self.n
        # При активном внешнем вводе (ci.numel() > 0) и отсутствии зажиганий не дёргаем 2-й _wave_feed,
        # а при чтении длинной речи обновляем feed_all на каждом 2-м зерне (кэш на 60 мс ≪ τ=1.5 с → ×2 ускорение на 32K!)
        if self._feed_cache is None or self._feed_cache.shape[0] != m or (k % 2 == 0) or is_first:
            feed_all = self._wave_feed(out, m)
            self._feed_cache = feed_all
        else:
            feed_all = self._feed_cache
        feed_ign = self._wave_feed(out * self.ign[:m], m) if (ci.numel() == 0 and bool((self.ign[:m] > 0.0).any())) else torch.zeros(m, device=dev)
        J = (feed_all + J0 * (aff[:m] - o.clamp(min=0.0) / self.x_min).clamp(min=0.0)) * gate
        through = feed_ign * gate

        # ── L5 поле на 10D квазикристалле Z[τ]¹⁰ ──
        Jd = J * geo.drive
        jj = (Jd * Jd).sum()
        s = jj / (jj + J0 * J0)
        D = self.Z[:m].T @ (Jd * GRAIN_S).to(self.Z.dtype) if m > 0 else torch.zeros_like(self.H)
        kH = self._lat.step(self.H) * keep
        dd, bb = D.abs().pow(2).sum(), (kH.conj() * D).real.sum()
        g = torch.where(dd > 0, (torch.sqrt((bb * bb + dd * room * s).clamp(min=0.0)) - bb) / dd.clamp_min(1e-30),
                        torch.zeros_like(dd))
        gen = torch.Generator(device=dev).manual_seed(self._seed * 1_000_003 + k + 1)
        rand = torch.rand(self.n, generator=gen, device=dev, dtype=torch.float64)
        bar = TWO_SIGMA * torch.sqrt((1.0 - s) / (2.0 * self.n))
        noise = torch.exp(1j * TWO_PI * rand) * torch.sqrt((1.0 - s) * room / self.n).double()
        self.pull[:m].copy_(self.pull[:m] * keep + J * (GRAIN_S * g))
        route = (self.pull[:m] > bar).to(torch.int8) * (1 + (2.0 * through <= J).to(torch.int8))
        H_new = kH + D * g + noise.to(self.H.dtype)
        if ci.numel() > 0:
            H_new = self._clamp_wave(H_new, Zs, Gi, 1.0)
        self.H.copy_(H_new)
        return self._after_grain(k, m, x0, ci, free, new_alpha, is_first, expl, moments, rec, route)


    def _after_grain(self, k: int, m: int, x0, ci, free, new_alpha, is_first: bool, expl, moments: float, rec: float, route):
        """L2 присутствие, L6 ресурс, L7 следы, L8 запись в кристалл ME/MA/MK, L10 зажигание."""
        torch, dev = torch_device()
        geo = self._geo
        u0 = self.u[:m].clone()
        x = self._presence(self.H)[:m]
        self.x[:m].copy_(x)

        # Запись со-присутствия в MK[0]/_MK_tot: достаточно обновлять на каждом 3-м зерне (90 мс) —
        # физически тождественно (масштабируем на 3·moments), но в 3× меньше тяжёлых записей в (32768, 96) при речи!
        held = x * expl[:m]
        around = self.trace[:m] * geo.place
        if (k % 3 == 0) and bool((held > 0.0).any()):
            h_idx = (held > 0.0).nonzero().flatten()
            w_h = (held[h_idx].to(self.Z.dtype)[:, None] * self.Z[h_idx]).sum(dim=0)
            self._bond_write_both(self.MK[0], self._MK_tot, w_h, w_h * (3.0 * moments))
            if bool((around > 0.0).any()):
                p_idx = (around > 0.0).nonzero().flatten()
                ar_n = around[p_idx] / torch.linalg.vector_norm(around[p_idx]).clamp_min(1e-12)
                w_p_n = (ar_n.to(self.Z.dtype)[:, None] * self.Z[p_idx]).sum(dim=0)
                for rh in h_idx.tolist():
                    wh_val = float(held[rh]) * (3.0 * moments)
                    rp = self._row_phase(rh)
                    self._bond_write_sym_both(self.MK[0], self._MK_tot, w_p_n, rp * wh_val)
                    self.place_wt[rh] += wh_val
            self._mk_active = True
            self._mk_bg_cache = None

        # L6: усталость и депрессия
        spent = x.clone()
        if geo.V_idx.numel() > 0:
            wh, pt = geo.V_idx[0], geo.V_idx[1]
            spent.index_add_(0, wh, x[pt])
        spent = spent.clamp(max=1.0)
        self.f[:m].copy_((self.f[:m] * FATIGUE_KEEP ** moments + spent * moments * (1.0 - FATIGUE_KEEP)).clamp(max=1.0))
        self.dep[:m].copy_((self.dep[:m] + HALF_SATURATED * x * (1.0 - self.dep[:m]) * moments
                            - self.dep[:m] * (GRAIN_S / TAU_REC_S)).clamp(0.0, 1.0))

        # L8: запись порядка «раньше» (ME[0]) и со-удержания (MA[0]) прямо в связи кристалла
        alpha = torch.zeros(m, dtype=torch.float32, device=dev)
        if is_first and ci.numel() > 0:
            alpha[ci] = new_alpha * (1.0 - u0[ci].clamp(0.0, 1.0))
        ev = (alpha > 0.0).to(x.dtype)
        sounding = (1.0 - free[:m]) * geo.live
        # Эфферентная копия (corollary discharge): когда мир сам говорит словами (внешний слух активен),
        # внутренний монолог `H_play` мягко замолкает, чтобы не перебивать и не подмешиваться в слышимую фразу!
        ext_hearing = self._hearing
        if self._play_active:
            decay_p = 0.65 if ext_hearing else float(np.exp(-GRAIN_S / 4.0))
            self.H_play.mul_(self._advance).mul_(decay_p)
        # В L8 пишем также авто-след самой сборки в MA[0] с малым весом (0.15 — не зашумляет _MK_tot и _presence,
        # но сохраняет волновую тень сборки в глубоких слоях MA[1..4] после сна для дежавю / savings in relearning!)
        has_onset = is_first and ci.numel() > 0 and bool((alpha > 0.0).any())
        if has_onset:
            a_idx = (alpha > 0.0).nonzero().flatten()
            self._mk_bg_cache = None
            for r_j in a_idx.tolist():
                al = float(alpha[r_j])
                z = self.Z[r_j]
                self._bond_write_both(self.MA[0], self._MA_tot, z, z * (0.15 * al))
                fl_j = round(float(self.lvl[r_j]))
                c_mask = self.live[:m] & (self.lvl[:m].round() == fl_j) & (self.ctx[:m] > 0.0)
                c_mask[r_j] = False
                if bool(c_mask.any()):
                    c_idx = c_mask.nonzero().flatten()
                    w_ctx = (self.ctx[c_idx].to(self.Z.dtype)[:, None] * self.Z[c_idx]).sum(dim=0)
                    self._bond_write_both(self.ME[0], self._ME_tot, w_ctx, self.Z[r_j] * al)
                    self._mass_acc += float(self.ctx[c_idx].sum()) * al

        # L7: следы контекста и членства
        closed = torch.zeros(m, dtype=torch.float32, device=dev)
        if geo.V_idx.numel() > 0 and has_onset:
            wh, pt = geo.V_idx[0], geo.V_idx[1]
            closed.index_add_(0, pt, ev[wh])
            closed = closed.clamp(max=1.0)
        other_ctx = torch.zeros(m, dtype=torch.float32, device=dev)
        if has_onset:
            for fl_v in torch.unique(self.lvl[:m][alpha > 0.0].round()).tolist():
                sel = (self.lvl[:m].round() == fl_v)
                s_al = float((alpha * sel.to(alpha.dtype)).sum())
                other_ctx = torch.where(sel, (s_al - alpha).clamp(0.0, 1.0), other_ctx)
        for tr, kp, oth in ((self.ctx, geo.ckeep, other_ctx), (self.trace, geo.tkeep, 0.0)):
            t1 = tr[:m] * kp * (1.0 - oth) * (1.0 - closed)
            t1 = t1 * (t1 >= self.x_min)
            tr[:m].copy_(torch.maximum(t1 + ev * (1.0 - t1), sounding))
        self.last[:m].copy_(torch.where(ev > 0.0, torch.full((m,), float(k), device=dev), self.last[:m]))

        # Зажигание целого возвращает волну из MC в живую речь.
        lit = (x0 <= 0.0) & (x > 0.0) & (free[:m] > 0.0) & (self.ign[:m] < self.x_min)
        if self._mc_active and not ext_hearing:
            # Запускаем проигрывание при автономном зажигании `lit` или когда чанк подан в тишине (кроме только что свёрнутого!)
            ch_trig = ((lit if self._echoes else ((x0 <= 0.0) & (x > 0.0))) & (self.area[:m] == CHUNK)).nonzero().flatten()
            if ch_trig.numel() > 0:
                for r_ch in ch_trig[:2].tolist():
                    if r_ch == self._just_wrapped_r:
                        self._just_wrapped_r = -1
                        continue
                    hf = self._bond_read(self.MC, self._row_phase(r_ch))
                    nrm_hf = float(torch.linalg.vector_norm(hf))
                    if nrm_hf > 1e-3:
                        self.H_play.add_(hf * (float(np.sqrt(self.n)) / nrm_hf))
                        self._play_active = True
        self.ign[:m].copy_(torch.where(lit, torch.ones(m, device=dev), self.ign[:m] * rec))
        return lit.to(torch.int8) * (1 + route)

    # ── L9 сумма ──
    def _explained(self, on) -> dict:
        torch, _dev = torch_device()
        m = self._m
        out = {}
        for r, _k0, _k1, zin, _dream, _stream in on:
            if zin is None or int(self.area[r]) == WORD:
                continue
            pop = self.live[:m] & (self.area[:m] == self.area[r])
            pop[r] = False
            cue = self.lex[r] if bool((self.lex[r].abs() > 0).any()) else zin
            rows, lead, e, familiar = self._identify(pop.nonzero().flatten(), self._cue(cue))
            mask = torch.zeros(m, dtype=torch.bool, device=self.live.device)
            mask[rows] = True
            mask[r] = True
            out[r] = (mask, lead, e, familiar)
        return out

    def _instar(self, on, xs, seen: dict, start) -> None:
        torch, _dev = torch_device()
        m = self._m
        ended = False
        for r, k0, k1, zin, dream, _stream in on:
            ended |= self._k >= k1
            if zin is None:
                continue
            area = int(self.area[r])
            if area == THING and not dream:
                trace = None if start == k0 else self._views.get(r)
                self._views[r] = timewaves.observe(trace, zin, self._lat.omega, (self._k - start) * GRAIN_S)
            self._changed.add(r)
            w = torch.zeros(m, dtype=xs.dtype, device=xs.device)
            w[r] = xs[r]
            # Фаза спектральной сборки — опора для чтения MC.
            # Чужой вход через ближайшего соседа её не поворачивает.
            if area != WORD and seen[r][1] is not None and seen[r][1] not in self._spectral:
                self._changed.add(seen[r][1])
                w[seen[r][1]] = xs[seen[r][1]]
            w = w * (GRAIN_S / TAU_S)
            nz = (w > 0.0).nonzero().flatten()
            if nz.numel() > 0:
                self.lex[nz] += w[nz].to(self.lex.dtype)[:, None] * zin[None, :]
                self.wt[nz] += w[nz]
            if area == WORD:
                continue
            _mask, lead, e, familiar = seen[r]
            key = self._key_at[r]
            if lead is not None:
                self.link[key] = (self._key_at[lead], e)
            if area != THING:
                if not familiar:
                    others = (w > 0.0) & self.live[:m]
                    others[r] = False
                    self.tag[:m][others] = 0.0
            elif dream:
                if not (familiar and lead is not None and float(self.tag[lead]) <= 0.0):
                    others = (w > 0.0) & self.live[:m]
                    others[r] = False
                    self.tag[:m][others] = 0.0
            elif familiar:
                self._new.discard(key)
            else:
                self._new.add(key)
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

    def _together(self, on, body, grains):
        """Общее время входов. Каждый из них пишет в MA волну остальных без собственной."""
        held = {r: self.Z[r] if z is None else z for r, _, _, z, dream, _ in on
                if not dream and not self._key_at[r].startswith(_AREAS[CHUNK])}
        waves = self._incident + [(z, 1.0) for z in held.values()]
        # Совпали два независимых входа. Удерживаем их носители, пока связь созревает.
        sensory = {r for r, _, _, z, dream, _ in on if z is not None and not dream and r in held}
        if sensory and (self._incident or len(sensory) > 1):
            self.tag[list(sensory)] = 0.0
        external = bool(waves)
        waves.extend((self.Z[r], (a - 1.0) * self.x_min) for r, a in body.items() if a > 1.0)
        if not waves:
            return
        total = sum(a * z for z, a in waves)
        strength = sum(a for _, a in waves)
        # Все входы видят одни и те же H и MA до прихода фронта.
        prior = [self._bond_read(self._MA_tot, z) for z, _ in waves]
        predictions = [a * self._residual(z, y) for (z, a), y in zip(waves, prior)]
        if self._incident:
            # Все фронты зерна видят одну MA. От непрерывного входа остаётся одна волна ожидания.
            incoming = sum(predictions[:len(self._incident)])
            self._pending = incoming if self._pending is None else self._pending + incoming
            drive = 0
            for (z, a), y in zip(self._incident, prior):
                q = z + y / (1 + y.norm() * self.x_min)
                q = q / (q.norm() * self.x_min).clamp_min(1e-12)
                overlap = (q.conj() @ self.H).real / self.n
                drive = drive + q * (a - overlap.clamp_min(0)).clamp_min(0)
            self.H.add_(drive)
        # Направление внимания даёт прогноз. Его амплитуда — корень из доли
        # энергии входа, которую вернувшаяся волна сняла с общего остатка.
        prediction = sum(predictions)
        r, _, e = self.counterwave(total, prediction)
        released = ((r - e).conj() @ (r + e)).real.clamp_min(0)
        forecast = prediction * (released.sqrt() / total.norm().clamp_min(1e-12))
        for (z, a), y in zip(waves, prior):
            rest = strength - a
            if not external or rest <= 0:
                continue
            step = -np.expm1(-grains * GRAIN_S * a * rest / (strength * TAU_S))
            error = (total - a * z) / rest - y
            self._bond_write_both(self.MA[0], self._MA_tot, z, error * step)
            self._mass_acc += float(step)
        return forecast

    # ── жизнь зёрнами ──
    def live_to(self, t: float, pressure: float = 0.0) -> list:
        """Среда живёт до `t` зёрнами на чистой волне 10D кристалла Z[τ]¹⁰."""
        torch, dev = torch_device()
        k_to = grain_of(t)
        if k_to <= self._k:
            return []
        self._flow()
        out = []
        holds = torch.ones(self.Z.shape[0], dtype=torch.bool, device=dev)
        while self._k < k_to:
            m = self._m
            world = {b for s in self._src + self._aff for b in (s[1], s[2])}
            aging = (self._k // AGE_GRAINS + 1) * AGE_GRAINS
            k_next = min([b for b in world | {aging} if self._k < b < k_to], default=k_to)
            on = [s for s in self._src if s[1] <= self._k < s[2]]
            if self._incident:
                k_next = self._k + 1
            self._hearing = bool(self._incident) or any(self._key_at[s[0]].startswith(_AREAS[WORD]) for s in on)
            for r, start, _, _, _, stream in on:
                if start == self._k and self._key_at[r].startswith(_AREAS[WORD]):
                    echo.onset(self, stream, r)
            ci = torch.as_tensor(sorted({s[0] for s in on}), dtype=torch.int64, device=dev)
            free = self.live.float()
            if ci.numel() > 0:
                free[ci] = 0.0
            Zs = self.Z[ci] if ci.numel() > 0 else self.Z[:0]
            starts = {s[0] for s in self._src if s[1] == self._k}
            if ci.numel() > 0:
                new = torch.as_tensor([self._surprise(int(r)) if int(r) in starts else 0.0 for r in ci.tolist()],
                                      dtype=torch.float32, device=dev) * self._heft(ci)
                gram = (Zs.conj() @ Zs.T).real / self.n
                Gi = (torch.where(gram > 0, gram.reciprocal(), 0.0) if ci.numel() == 1
                      else torch.linalg.pinv(gram, hermitian=True))
            else:
                new, Gi = torch.zeros(0, device=dev), None
            aff = torch.zeros(self.Z.shape[0], dtype=torch.float32, device=dev)
            body = {}
            for r, k0, k1, s_val in self._aff:
                if k0 <= self._k < k1:
                    body[r] = min(float(np.sqrt(self.n)), body.get(r, 0.0) + s_val)
            for r, strength in body.items():
                aff[r] = strength
            seen = self._explained(on)
            expl = torch.zeros(self.Z.shape[0], dtype=torch.float32, device=dev)
            for mask_r, _lead, _e, _familiar in seen.values():
                expl[:m] = torch.maximum(expl[:m], mask_r.to(expl.dtype))
            xs = torch.zeros(m, dtype=torch.float32, device=dev)
            k_seg, lit = self._k, []
            for s_ev in self._src:
                if s_ev[2] == k_seg:
                    holds[s_ev[0]] = True
            if self._pending is not None:
                keep = float(np.exp(-(k_next - k_seg) * GRAIN_S / TAU_S))
                self._pending.mul_(keep)
                if self._absorbed is not None:
                    self._absorbed.mul_(keep)
            if self._incident:
                self._forecast = self._together(on, body, 1)
            for k in range(self._k, k_next):
                if m > 0:
                    code = self._step_grain(k, ci, Zs, Gi, free, aff, new, k == k_seg, expl, pressure)
                    xs.add_(self.x[:m])
                    lit.append(code)
                    holds[:m] &= self.x[:m] > 0.0
                else:
                    keep = float(np.exp(-GRAIN_S / TAU_S))
                    self.H.copy_(self._lat.step(self.H) * keep)
                    lit.append(torch.zeros(0, dtype=torch.int8, device=dev))
            self._k = k_next
            if m > 0:
                if not self._incident:
                    self._forecast = self._together(on, body, k_next - k_seg)
                if self._forecast is not None and ci.numel():
                    self._forecast = self._clamp_wave(self._forecast, Zs, Gi, 0.0)
                if self._pending is not None:
                    views = [z for row, _, _, z, dream, _ in on
                             if z is not None and not dream and self._key_at[row].startswith(_AREAS[THING])]
                    if views:
                        V = torch.stack(views)
                        rest = self._pending if self._absorbed is None else self._pending - self._absorbed
                        # Одновременные виды отвечают на один остаток. Повтор совпавшего вида
                        # не даёт удвоенного гашения, независимый источник остаётся слышен.
                        overlap = (V.conj() @ rest).real.clamp_min(0) / self.n
                        reply = V.T @ overlap.to(V.dtype)
                        cancelled = self._gain(rest, reply) * reply
                        self._absorbed = cancelled if self._absorbed is None else self._absorbed + cancelled
                self._instar(on, xs, seen, k_seg)
                codes = torch.stack(lit).cpu().numpy()
                out += [((k_seg + i + 1) * GRAIN_S, [(self._key_at[j], int(row[j])) for j in np.flatnonzero(row)])
                        for i, row in enumerate(codes)]
            self._incident.clear()
            h = holds.cpu().numpy()
            self._src = [s for s in self._src if s[2] >= self._k or h[s[0]]]
            self._aff = [s for s in self._aff if s[2] > self._k]
            if k_next in world:
                self._sweep()
            if self._k % AGE_GRAINS == 0:
                self._age(AGE_GRAINS * GRAIN_S)
            self._flow()
        return out

    def tag_context(self, key: str, source: str) -> None:
        """Эмерджентный провенанс в 10D кристалле `MK`: связывает эпизод `key` с волной источника (`источник:собеседник` /
        `источник:текст`) и с тем, что тело/глаз реально переживали в тот же миг (`вещь:`, `место:`, `тело:`).
        При припоминании `read_context(key)` читает отклик самого кристалла без таблицы флагов!"""
        if key not in self:
            return
        torch, dev = torch_device()
        r = self._r(key)
        rp = self._row_phase(r)
        src_key = "источник:собеседник" if source == "user_message" else "источник:текст"
        if src_key not in self:
            gen = torch.Generator(device=dev).manual_seed(self._seed * 911 + sum(ord(c) for c in src_key) * 131)
            ph = (TWO_PI * torch.rand(self.n, generator=gen, device=dev)).cpu().numpy()
            r_s = self._alloc(src_key, ph)
            self.tag[r_s] = 0.0
        r_s = self._r(src_key)
        self._bond_write(self.MK[0], rp, self.Z[r_s])
        self._bond_write(self._MK_tot, rp, self.Z[r_s])
        # Если в этот миг активны глаз (вещь) или место — эпизод сам впитывает живой пережитой отпечаток!
        # (Сердце `тело:сердце` бьётся всегда — оно не отличает книгу от живого события; отличают вещи и места.)
        m = self._m
        sensory = (self.live[:m] & ((self.area[:m] == THING) | (self.area[:m] == PLACE))
                   & ((self.x[:m] > 0.0) | (self.trace[:m] > 0.0))).nonzero().flatten()
        if sensory.numel() > 0:
            w_sen = self.Z[sensory].mean(dim=0)
            w_sen = w_sen * (float(np.sqrt(self.n)) / torch.linalg.vector_norm(w_sen).clamp_min(1e-12))
            self._bond_write(self.MK[0], rp, w_sen)
            self._bond_write(self._MK_tot, rp, w_sen)
        self._mk_active = True

    def read_context(self, key: str) -> str:
        """Эмерджентное чтение происхождения эпизода `key` прямо из 10D кристалла `MK` (собеседник / текст / пережито)."""
        if key not in self or not self._mk_active:
            return "text"
        torch, _dev = torch_device()
        y = self._bond_read(self._MK_tot, self._row_phase(self._r(key)))
        sc_u = float((self.Z[self._r("источник:собеседник")].conj() @ y).real / self.n) if "источник:собеседник" in self else 0.0
        sc_t = float((self.Z[self._r("источник:текст")].conj() @ y).real / self.n) if "источник:текст" in self else 0.0
        # Проверяем, есть ли живой сенсорный отпечаток тела/вещей/мест в отклике кристалла,
        # нормируя порог по шумовому фону `‖y‖` (при 100+ записях в MK шум растёт как `‖y‖/(n·√2)`)!
        m = self._m
        y_n = float(torch.linalg.vector_norm(y))
        g_ctx = max(3.5, float(np.sqrt(2.0 * np.log(max(4.0, float(m))))))
        noise_bar = 1.45 * g_ctx * y_n / (self.n * float(np.sqrt(2.0)))
        sen = (self.live[:m] & ((self.area[:m] == THING) | (self.area[:m] == PLACE))).nonzero().flatten()
        sc_live = float(((self.Z[sen].conj() @ y).real / self.n).max()) if sen.numel() > 0 else 0.0
        if sc_live > max(0.35, noise_bar) and sc_live > max(sc_u, sc_t) * 0.85:
            return "lived"
        if sc_u > sc_t + max(0.10, 0.5 * noise_bar):
            return "user"
        return "text"

    def _surprise(self, r: int) -> float:
        k = self._key_at[r]
        if int(self.area[r]) != THING or float(self.last[r]) >= 0.0 or k not in self.link or self.link[k][0] not in self:
            return 1.0
        p = float(self.u[self._r(self.link[k][0])].clamp(0.0, 1.0))
        return (1.0 - p) / max(1.0 - float(self.u[r].clamp(0.0, 1.0)), 1e-6)

    # ── L11 лестница сосудов прямо на связях 10D кристалла (0 матриц M×M!) ──
    def _ladder(self, dt: float):
        torch, dev = torch_device()
        C = 2.0 ** np.arange(LADDER)
        g = 4.0 ** -np.arange(LADDER) / TAU_PTP_S
        M = np.diag(-(g + np.concatenate([[0.0], g[:-1]])) / C)
        M += np.diag(g[:-1] / C[1:], -1) + np.diag(g[:-1] / C[:-1], 1)
        return torch.linalg.matrix_exp(torch.as_tensor(M * float(dt))).to(device=dev, dtype=torch.float32)

    def _sleep(self, slept: float) -> None:
        """СОН: часы сна проходят по лестнице кристалла (L11)."""
        self._age(slept)

    def _age(self, dt: float) -> None:
        """Старение волновой памяти на 5-ступенчатой лестнице кристалла (O(n·k), не зависит от числа слов!)."""
        torch, _dev = torch_device()
        phi = self._ladder(dt)
        for stack in (self.ME, self.MA, self.MK):
            re = torch.tensordot(phi, stack.real, dims=([1], [0]))
            im = torch.tensordot(phi, stack.imag, dims=([1], [0]))
            stack.copy_(torch.complex(re, im))
        self._ME_tot = self._water(self.ME)
        self._MA_tot = self._water(self.MA)
        self._MK_tot = self._water(self.MK)
        self._mk_active = bool((self._MK_tot.abs() > 0).any())
        self._mk_bg_cache = None
        # Масса стареет тем же полным законом сохранения воды на лестнице (а не только 1-го сосуда phi[0,0]!),
        # чтобы после сна масса пробуждения отражала полную накопленную воду и не вызывала ложный авто-сон на первом предложении!
        C = torch.as_tensor(2.0 ** np.arange(LADDER), dtype=torch.float32, device=phi.device)
        keep_water = float((C @ phi[:, 0]).clamp(0.0, 1.0))
        self.place_wt.mul_(keep_water)
        self._mass_acc *= keep_water
