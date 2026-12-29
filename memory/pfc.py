"""Prefrontal cortex (PFC) algorithms over the 10D WaveCore crystal:
role binding, Level-5 attention, abstract rules MR, goal holding and bridge/goal_plan."""
from __future__ import annotations

import numpy as np

from house.device import torch_device
from house.laws import MOMENT_S, TWO_SIGMA
from memory import timewaves

WORD = 0
TAU_S = 1.5


class PFCMixin:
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

