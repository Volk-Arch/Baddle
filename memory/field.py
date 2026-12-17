"""Среда мысли (`WaveCore` / `BeliefCore`) — состояние на 10D золотом квазикристалле Z[τ]¹⁰ БЕЗ матриц синапсов M×M.

Все долговременные связи («раньше» `ME`, со-удержание `MA`, со-возбуждение и контекст места `MK`) хранятся в
локальных комплексных связях 10D кристалла `(LADDER, n, k)` — фиксированный объём VRAM, 0 матриц `cap × cap`!
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_PI
from memory.core import (_AREAS, BODY, CHUNK, GRAIN_S, K_BONDS, LADDER, N_UNITS, NAME, OMEGA_ECHO_RAD_S, OTHER, PLACE,  # noqa: F401
                         TAU_S, THING, WORD, Core, grain_of)
from memory.crystal import lattice as _crystal_lattice

#: состояние строки — вещественные · комплексные волны (n)
_ROWS = ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull", "lvl", "span", "tag", "last", "wt", "place_wt")
_WAVES = ("Z", "lex")
#: активность — гаснет при пробуждении; прочее — память
_ACTIVE = ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull")


class BeliefCore(Core):
    """Волновая среда на 10D золотом квазикристалле Z[τ]¹⁰ (по умолчанию n = 16 384 узлов, 64 связи/узел → 1M связей)."""

    def __init__(self, n_units: int = N_UNITS, seed: int = 42, k_bonds: int = K_BONDS):
        self.n, self._seed = int(n_units), int(seed)
        kb = int(k_bonds)
        self._lat = _crystal_lattice(self.n, kb, GRAIN_S)
        self._lat_echo = _crystal_lattice(self.n, kb, GRAIN_S, omega=OMEGA_ECHO_RAD_S, order=8)
        self._lat_echo5 = _crystal_lattice(self.n, kb, 5.0 * GRAIN_S, omega=OMEGA_ECHO_RAD_S, order=14)
        self._row: dict[str, int] = {}
        self._key_at: list = []
        self._free: list = []
        self._labels: dict[str, str] = {}
        self._use_labels: bool = True                              # False → игнорировать _labels, читать только из MC_ph
        self._cortex = None                                        # слухо-моторная кора (фонемный декодер при пустых/выкл _labels)
        self.link: dict[str, tuple] = {}
        self._members: dict[int, dict[int, float]] = {}            # разреженное дерево целое → {часть: вес}
        self._born = 0
        self._k = 0
        self._src: list = []
        self._aff: list = []
        self._last: dict = {}
        self._new: set = set()
        self.episodes: list = []
        self._stale, self._ax, self._Zc, self._geo = True, None, None, None
        self._ax_buf, self._zc_buf = None, None
        self._feed_cache = None
        self._mass_acc: float = 0.0
        self._rp_cache: dict = {}
        self.Z = None
        self._alloc_tensors(64)
        torch, dev = torch_device()
        self.H = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.H_echo = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.H_play = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        # Префронтальный буфер цели (PFC working-goal gate): защищённая волна удержания цели для многошагового вывода
        self.H_goal = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self._goal_active = False
        self._goal_target_r: int = -1
        self._echo_has = False
        self._echo_grains = 0
        self._play_active = False
        self._just_wrapped_r = -1
        # Диагональный унитарный оператор ролевого связывания `Φ_role` (различает позиции/роли слов в предложении)
        _rgen = torch.Generator(device=dev).manual_seed((self._seed * 2654435761 ^ 0x51A7F3) & 0x7FFFFFFFFFFFFFFF)
        self._role_phi = torch.exp(1j * TWO_PI * torch.rand(self.n, generator=_rgen, device=dev, dtype=torch.float32)).to(torch.complex64)
        self._role_cache: dict[int, object] = {}
        # Три 5-ступенчатые лестницы Benna–Fusi + структурная волновая память абстракций `MC` прямо на связях 10D кристалла!
        shape = (LADDER, self.n, self._lat.k)
        self.ME = torch.zeros(shape, dtype=torch.complex64, device=dev)
        self.MA = torch.zeros(shape, dtype=torch.complex64, device=dev)
        self.MK = torch.zeros(shape, dtype=torch.complex64, device=dev)
        self.MC = torch.zeros((self.n, self._lat.k), dtype=torch.complex64, device=dev)
        # 2-й кортикальный этаж: память абстрактных правил/схем `MR` на связях 10D кристалла (роль/контекст A → следствие B)
        self.MR = torch.zeros((self.n, self._lat.k), dtype=torch.complex64, device=dev)
        # Универсальная моторная область `MM` + след пригодности `EM` (3-факторная пластичность дофамин/боль на связях 10D!)
        self.MM = torch.zeros((self.n, self._lat.k), dtype=torch.complex64, device=dev)
        self._EM = torch.zeros((self.n, self._lat.k), dtype=torch.complex64, device=dev)
        self._motor_rng = np.random.default_rng(self._seed + 77)
        self._motor_last_err: float = 1.0
        self._motor_r_base: float = 0.0
        self._ME_tot = torch.zeros((self.n, self._lat.k), dtype=torch.complex64, device=dev)
        self._MA_tot = torch.zeros((self.n, self._lat.k), dtype=torch.complex64, device=dev)
        self._MK_tot = torch.zeros((self.n, self._lat.k), dtype=torch.complex64, device=dev)
        self._mk_active = False
        self._mc_active = False
        self._mm_active = False
        self._mr_active = False
        # 12 нуль-зондов на GPU для самокалибровки фона глубоких слоёв MK[1..4] (дежавю / savings in relearning)
        _ngen = torch.Generator(device=dev).manual_seed((self._seed * 11400714819323198485 ^ 0xD3A7B1) & 0x7FFFFFFFFFFFFFFF)
        self._null_probes = torch.exp(1j * TWO_PI * torch.rand((12, self.n), generator=_ngen, device=dev, dtype=torch.float32)).to(torch.complex64)
        self._mk_bg_cache = None
        # 5-й уровень обучения (мета-внимание + мета-пластичность без backprop):
        # обучает веса между 4 осями `attend(mode="auto")` (content/causal/causal2/rule), остроту `p`,
        # волновой контекстный гейт `_att_gate (4, n)` и скорость пластичности от удивления RPE.
        self._att_axes = ("content", "causal", "causal2", "rule")
        self._att_theta = np.zeros(len(self._att_axes), dtype=np.float32)
        self._att_sharp: float = 3.0
        self._att_gate = torch.zeros((len(self._att_axes), self.n), dtype=torch.complex64, device=dev)
        self._att_r_base: float = 0.0
        self._meta_plasticity: float = 1.0
        self._att_updates: int = 0
        self._att_last: dict | None = None

    @property
    def _m(self) -> int:
        return len(self._key_at)

    # ── запись: вход мира, тело, ключ мира ──
    def input(self, area: int, wave, t0: float, t1: float, onset: bool = True, key: "str | None" = None,
              label: "str | None" = None, naming: bool = False, replay: bool = False) -> str:
        now = self._driving(area)
        if not onset and now is not None:
            k = now
        else:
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
        self._sound(k, wave, t0, t1, replay)
        return k

    def feel(self, key: str, wave, t0: float, t1: float, a: float) -> None:
        r = self._r(key) if key in self else self._alloc(str(key), wave)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        self._aff.append([r, k0, max(k0 + 1, int(round(float(t1) / GRAIN_S))),
                          min(float(np.sqrt(self.n)), max(0.0, float(a)))])

    def wrap(self, floor: int) -> "str | None":
        m = self._m
        if m == 0:
            return None
        parts = (self._speech() & (self.lvl[:m] < float(floor)) & (self.trace[:m] > 0.0)).nonzero().flatten()
        if parts.numel() == 0:
            return None
        self.tag[parts] = 0.0
        if parts.numel() == 1:
            return self._key_at[int(parts[0])]
        w = self.trace[parts]
        # Суперпозиция целого: семантическое ядро (взвешенное heft / √wt) + ролевой/позиционный фазовый binding
        # `Φ_role^pos ⊙ Z[part]` по порядку звучания `last`!
        # Семантическая часть (вес 0.50) сохраняет поиск по смыслу/вопросу в `surfaced()`,
        # а ролевая часть (вес 0.866) делает перестановку субъекта и объекта («кот ловит лису» vs «лиса ловит кота»)
        # чётко ниже порога тождества `HALF_SATURATED=0.5`, не склеивая разные роли в один чанк!
        heft = self._heft(parts)
        torch, _dev = torch_device()
        sal = w * heft / self.wt[parts].clamp(min=0.25).sqrt()
        sem_wave = (sal.to(self.Z.dtype)[:, None] * self.Z[parts]).sum(0)
        sem_nrm = float(torch.linalg.vector_norm(sem_wave).clamp_min(1e-12))
        sem_u = sem_wave / sem_nrm
        order_idx = torch.argsort(self.last[parts], stable=True)
        ord_parts = parts[order_idx]
        ord_sal = sal[order_idx]
        role_wave = torch.zeros_like(sem_wave)
        for pos, (pt_r, w_r) in enumerate(zip(ord_parts.tolist(), ord_sal.tolist())):
            role_wave = role_wave + (float(w_r) * self._role_bind(self.Z[pt_r], pos))
        role_nrm = float(torch.linalg.vector_norm(role_wave).clamp_min(1e-12))
        role_u = role_wave / role_nrm
        comb_wave = 0.50 * sem_u + 0.866 * role_u
        ph = np.angle(comb_wave.cpu().numpy()).astype(float) % TWO_PI
        key = self._meet(CHUNK, ph, floor, False)
        r = self._row[key]
        is_new_chunk = (r not in self._members) or not self._members.get(r)
        self.lvl[r] = float(floor)
        # Фиксируем отмотанную волну `H_fwd` в 10D кристалл MC только для НОВОЙ сборки (чтобы короткий вопрос
        # вроде «Почему у меори плоские лодки?» не перезаписывал собой уже выученный факт из книги!)
        if is_new_chunk:
            self.snapshot_echo(r)
        self.H_echo.zero_()
        self._echo_has = False
        self._echo_grains = 0
        # Помечаем время окончания wrap, чтобы только что свёрнутый чанк не влил себя в H_play на следующем зерне
        self._just_wrapped_r = r
        d = self._members.setdefault(r, {})
        if is_new_chunk:
            for pt, wv in zip(parts.tolist(), w.tolist()):
                d[int(pt)] = d.get(int(pt), 0.0) + float(wv)
        if not float(self.span[r]) > 0.0:
            self.span[r] = self.span[parts].sum()
        self._restructure()
        self._input(r, ph, self._k, self._k + 1, False)
        return key

    def wake_at(self, t: float, slept: float = 0.0) -> None:
        if slept > 0.0:
            self._sleep(slept)
        self._k = grain_of(t)
        self._src, self._aff, self._last = [], [], {}
        self.H.zero_()
        self.H_echo.zero_()
        self.H_play.zero_()
        self.H_goal.zero_()
        self._goal_active = False
        self._goal_target_r = -1
        self._echo_has = False
        self._echo_grains = 0
        self._play_active = False
        self._just_wrapped_r = -1
        self._EM.zero_()
        for name in _ACTIVE:
            getattr(self, name).zero_()
        self.last.fill_(-1.0)

    def now(self):
        from memory.readings import Now
        return Now(self)

    # ── законы входа ──
    def _meet(self, area: int, phases, floor, view: bool) -> str:
        lead, e, known = self.explain(area, phases, floor)
        if lead is not None and known and not view:
            self.tag[self._r(lead)] = 0.0
            return lead
        key = self._recruit(_AREAS[area], phases)
        if lead is not None:
            self.link[key] = (lead, e)
        return key

    def _name(self, form: str, wave) -> None:
        now = self.now()
        thing = now.driven(THING)
        if thing is None:
            return
        self.tag[self._r(thing)] = 0.0
        self._new.discard(thing)
        own, share = now.name_after(thing)
        lex = own if share > HALF_SATURATED else now.lexeme_of(form)
        r = self._r(lex) if lex is not None else self._row[self._recruit("имя:", wave)]
        m = self._r(form)
        self.lvl[r] = max(float(self.lvl[r]), 1.0 + float(self.lvl[m]))
        self.lex[r] += self._z(wave)
        self.wt[r] += 1.0
        self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
        d = self._members.setdefault(r, {})
        d[m] = d.get(m, 0.0) + 1.0
        r_th = self._r(thing)
        self._bond_write(self.ME[0], self._row_phase(r_th), self.Z[m])
        self._bond_write(self._ME_tot, self._row_phase(r_th), self.Z[m])
        self.tag[r] = self.tag[m] = 0.0
        # Впекаем волну формы слова в 10D кристалл MC за лексемой `имя:*` (чтобы имена тоже жили в волне MC!)
        self._bond_write(self.MC, self._row_phase(r), self.Z[m])
        self._mc_active = True
        self._restructure()

    def _sound(self, key: str, phases, t0: float, t1: float, dream: bool) -> None:
        r = self._r(key)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        k1 = max(k0 + 1, int(round(float(t1) / GRAIN_S)))
        for s in self._src:
            if s[0] == r and s[1] <= k0 <= s[2]:
                s[2] = max(s[2], k1)
                if phases is not None and s[3] is not None:
                    s[3] = self._z(phases)
                return
        self._input(r, phases, k0, k1, dream)

    def _input(self, r: int, phases, k0: int, k1: int, dream: bool) -> None:
        if not float(self.span[r]) > 0.0:
            self.span[r] = (k1 - k0) * GRAIN_S
        self._src = [s for s in self._src if s[0] != r or s[2] >= self._k]
        self._src.append([r, k0, k1, None if phases is None else self._z(phases), bool(dream)])

    def _driving(self, area: int) -> "str | None":
        k = self._last[area] if area in self._last else None
        if k is None or k not in self:
            return None
        r = self._r(k)
        return k if any(s[0] == r and s[1] <= self._k and (self._k <= s[2] or float(self.x[r]) > 0.0) for s in self._src) else None

    # ── строение (ТОЛЬКО векторы узлов и волны (cap, n), 0 матриц cap × cap!) ──
    def _alloc_tensors(self, cap: int) -> None:
        torch, dev = torch_device()
        k = 0 if self.Z is None else self.Z.shape[0]
        new = {name: torch.zeros(cap, dtype=torch.float32, device=dev) for name in _ROWS}
        new["last"].fill_(-1.0)
        new.update({name: torch.zeros((cap, self.n), dtype=torch.complex64, device=dev) for name in _WAVES})
        new["area"] = torch.full((cap,), OTHER, dtype=torch.int64, device=dev)
        new["live"] = torch.zeros(cap, dtype=torch.bool, device=dev)
        for name, t in new.items():
            if k:
                t[:k] = getattr(self, name)
            setattr(self, name, t)
        self._restructure()

    def _alloc(self, key: str, phases) -> int:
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
        return str(key)

    def _r(self, key) -> int:
        return self._row[self._key(key)]

    def __contains__(self, key) -> bool:
        return key is not None and self._key(key) in self._row

    def _release(self, rows) -> None:
        from house.laws import TWO_SIGMA
        torch, dev = torch_device()
        rows = sorted(set(int(r) for r in rows))
        if not rows:
            return
        m = self._m
        pl_rows = (self.live[:m] & (self.area[:m] == PLACE)).nonzero().flatten()
        for r in rows:
            if self._key_at[r] in self._new:
                self._new.discard(self._key_at[r])
                if int(self.area[r]) == THING and float(self.wt[r]) > 0.0:
                    at = None
                    if pl_rows.numel() > 0:
                        y = self._bond_read(self._MK_tot, self._row_phase(r))
                        sc = (self.Z[pl_rows].conj() @ y).real / self.n
                        j = int(sc.argmax())
                        if float(sc[j]) > TWO_SIGMA / float(np.sqrt(2.0 * self.n)):
                            at = self._key_at[int(pl_rows[j])]
                    self.episodes.append((np.angle(self.Z[r].cpu().numpy()).astype(float) % TWO_PI, at, 0.0))
        ix = torch.as_tensor(rows, device=dev)
        for name in _ROWS + _WAVES:
            getattr(self, name)[ix] = 0
        self.last[ix] = -1.0
        self.live[ix], self.area[ix] = False, OTHER
        row_set = set(rows)
        for r in rows:
            self._members.pop(r, None)
        for wh in list(self._members):
            d = self._members[wh]
            for r in row_set:
                d.pop(r, None)
            if not d:
                self._members.pop(wh, None)
        gone = {}
        for r in rows:
            key, self._key_at[r] = self._key_at[r], None
            self._free.append(r)
            self._row.pop(key)
            self._labels.pop(key, None)
            gone[key] = self.link[key] if key in self.link else None
        for _ in range(len(gone)):
            self.link = {k: (v if v[0] not in gone or gone[v[0]] is None else (gone[v[0]][0], v[1] * gone[v[0]][1]))
                         for k, v in self.link.items()}
        self.link = {k: v for k, v in self.link.items() if k in self._row and v[0] in self._row and v[0] != k}
        self._last = {a: k for a, k in self._last.items() if k in self}
        self._restructure()

    def _restructure(self) -> None:
        self._stale, self._ax, self._Zc, self._feed_cache = True, None, None, None

    def _recruit(self, kind: str, phases) -> str:
        key = f"{kind}#{self._born}"
        self._born += 1
        r = self._alloc(key, phases)
        # Экономия при переучивании («дежавю» Эббингауза): если забытая после сна сборка
        # всё ещё имеет глубокую волновую тень в MA[1..4]/MK[1..4] (z_score >= 4.0), она сразу
        # захватывается (`tag = 0.0`) без повторного вымывания!
        if self.familiarity(phases)["deja_vu"]:
            self.tag[r] = 0.0
        else:
            self.tag[r] = 1.0
        return key

    def _sweep(self) -> None:
        torch, dev = torch_device()
        m = self._m
        if m == 0:
            return
        busy = (self.x[:m] > 0) | (self.trace[:m] > 0)
        if self._src:
            busy[torch.as_tensor([s[0] for s in self._src if s[0] < m], device=dev, dtype=torch.long)] = True
        self._release((self.live[:m] & (self.tag[:m] > 0) & ~busy).nonzero().flatten().tolist())

    def _flow(self) -> None:
        """Разреженная структура под потоком: окна этажей и пары (целое → часть) — 0 матриц M×M!"""
        if not self._stale:
            return
        torch, dev = torch_device()
        m = self._m
        live = self.live[:m].to(self.x.dtype)
        wh_list, pt_list, wc_list, pc_list = [], [], [], []
        has_child = torch.zeros(m, dtype=torch.float32, device=dev)
        for wh, parts in self._members.items():
            if wh < m and self.live[wh]:
                is_chunk = int(self.area[wh]) == CHUNK
                for pt in parts:
                    if pt < m and self.live[pt]:
                        wh_list.append(wh)
                        pt_list.append(pt)
                        has_child[wh] = 1.0
                        if is_chunk:
                            wc_list.append(wh)
                            pc_list.append(pt)
        V_idx = (torch.tensor([wh_list, pt_list], dtype=torch.long, device=dev)
                 if wh_list else torch.zeros((2, 0), dtype=torch.long, device=dev))
        Vc_idx = (torch.tensor([wc_list, pc_list], dtype=torch.long, device=dev)
                  if wc_list else torch.zeros((2, 0), dtype=torch.long, device=dev))
        own, above = self._windows()
        self._geo = SimpleNamespace(
            live=live, V_idx=V_idx, Vc_idx=Vc_idx,
            drive=live * (1.0 - has_child * (self.area[:m] == CHUNK).to(live.dtype)),
            place=live * (self.area[:m] == PLACE).to(live.dtype),
            ckeep=torch.exp(-GRAIN_S / own), tkeep=torch.exp(-GRAIN_S / above),
        )
        self._axes()
        self._stale = False

    def _windows(self):
        torch, dev = torch_device()
        m = self._m
        if m == 0:
            z = torch.zeros(0, dtype=torch.float32, device=dev)
            return z, z
        lv = self.lvl[:m].round().long()
        lo, hi = int(lv.min()), int(lv.max()) + 1
        has = (self._speech() & (self.span[:m] > 0)).to(self.span.dtype)
        mean = []
        for f in range(lo, hi + 1):
            sel = has * (lv == f).to(has.dtype)
            n = float(sel.sum())
            mean.append(float((self.span[:m] * sel).sum()) / n if n > 0 else None)
        s0 = mean[-lo]
        tau = [TAU_S * max(1.0, s / s0) if s is not None and s0 is not None else TAU_S for s in mean]
        for i in range(1, len(tau)):
            tau[i] = max(tau[i], tau[i - 1])
        tau = torch.as_tensor(tau, dtype=self.span.dtype, device=dev)
        return tau[lv - lo], tau[(lv - lo + 1).clamp(max=hi - lo)]

    def _speech(self):
        m = self._m
        return self.live[:m] & ((self.area[:m] == WORD) | (self.area[:m] == CHUNK))

    def _heft(self, rows):
        torch, _dev = torch_device()
        m = self._m
        pop = (self.live[:m] & (self.span[:m] > 0)).to(self.span.dtype)
        same = ((self.area[None, :m] == self.area[rows][:, None])
                & (self.lvl[None, :m] == self.lvl[rows][:, None])).to(self.span.dtype) * pop[None, :]
        mean = (same @ self.span[:m]) / same.sum(1).clamp_min(1.0)
        return torch.where(mean > 0, self.span[rows] / mean.clamp_min(1e-12), torch.ones_like(mean))

    def _inside(self, area: int):
        torch, dev = torch_device()
        m = self._m
        if m == 0:
            return torch.zeros(0, dtype=torch.long, device=dev)
        mask = self.live[:m] & (self.area[:m] == area) & (self.x[:m] > 0)
        on = [s[0] for s in self._src if s[1] <= self._k and s[0] < m]
        if on:
            mask[torch.as_tensor(on, device=dev, dtype=torch.long)] = False
        return mask.nonzero().flatten()

    @property
    def x_min(self) -> float:
        return 1.0 / float(np.sqrt(self.n))

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def lived_to(self) -> float:
        return self._k * GRAIN_S

    # ── связка (чистая волновая память 10D кристалла ME/MA/MK + узлы Z/lex) ──
    _VECS = (("floors", "lvl"), ("weights", "wt"), ("spans", "span"), ("place_wt", "place_wt"))

    def to_dict(self) -> dict:
        rows = [r for r, k in enumerate(self._key_at) if k is not None]
        key = self._key_at
        ph = np.angle(self.Z[: self._m].cpu().numpy())
        lex = self.lex[: self._m].cpu().numpy()
        tag = self.tag[: self._m].cpu().numpy()
        unfold = [[key[wh], key[pt], float(w)] for wh, parts in self._members.items() if wh < self._m and key[wh]
                  for pt, w in parts.items() if pt < self._m and key[pt]]
        out = {
            "n_units": self.n, "seed": self._seed, "k_bonds": self._lat.k,
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "sums": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows if np.any(lex[r])},
            "tagged": [key[r] for r in rows if tag[r] > 0],
            "labels": {k: v for k, v in self._labels.items() if k in self._row},
            "links": [[k, v[0], float(v[1])] for k, v in self.link.items()],
            "unfold": unfold,
            "born": int(self._born),
            "mass": float(self._mass_acc),
            "new": sorted(k for k in self._new if k in self._row),
            "episodes": [[np.round(p, 6).tolist(), at, float(age)] for p, at, age in self.episodes],
            # Сырые комплексные массивы 10D кристалла — упаковщик `.baddle` кладёт их прямо в бинарные `.npy`!
            "crystal_ME": self.ME.cpu().numpy(),
            "crystal_MA": self.MA.cpu().numpy(),
            "crystal_MK": self.MK.cpu().numpy(),
            "crystal_MC": self.MC.cpu().numpy(),
            "crystal_MM": self.MM.cpu().numpy(),
            "crystal_MR": self.MR.cpu().numpy(),
            "att_meta": {
                "theta": [round(float(v), 6) for v in self._att_theta.tolist()],
                "sharp": round(float(self._att_sharp), 4),
                "r_base": round(float(self._att_r_base), 6),
                "meta_plasticity": round(float(self._meta_plasticity), 4),
                "updates": int(self._att_updates),
            },
            "crystal_MG": self._att_gate.cpu().numpy(),
        }
        for name, attr in self._VECS:
            v = getattr(self, attr)[: self._m].cpu().numpy()
            out[name] = {key[r]: (int(v[r]) if attr == "lvl" else float(v[r])) for r in rows if v[r] > 0}
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), seed=int(d["seed"]),
                   k_bonds=int(d["k_bonds"]) if "k_bonds" in d else K_BONDS)
        torch, dev = torch_device()
        for k, ph in d["nodes"].items():
            inst._alloc(str(k), ph)
        row = inst._row
        for a, b, w in d["unfold"]:
            inst._members.setdefault(row[str(a)], {})[row[str(b)]] = float(w)
        for name, attr in cls._VECS:
            if name in d:
                for k, v in d[name].items():
                    getattr(inst, attr)[row[str(k)]] = float(v)
        for k, (re, im) in d["sums"].items():
            inst.lex[row[str(k)]] = torch.as_tensor(np.asarray(re) + 1j * np.asarray(im), dtype=torch.complex64, device=dev)
        for k in d["tagged"]:
            inst.tag[row[str(k)]] = 1.0
        inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
        inst.link = {str(k): (str(lead), float(e)) for k, lead, e in d["links"]}
        inst._born = int(d["born"])
        inst._mass_acc = float(d["mass"])
        inst._new = {str(k) for k in d["new"]}
        inst.episodes = [(np.asarray(ph, dtype=float), None if at is None else str(at), float(age))
                         for ph, at, age in d["episodes"]]
        for cname, attr in (("crystal_ME", "ME"), ("crystal_MA", "MA"), ("crystal_MK", "MK"),
                            ("crystal_MC", "MC"), ("crystal_MM", "MM"), ("crystal_MR", "MR"),
                            ("crystal_MG", "_att_gate")):
            if cname in d and d[cname] is not None:
                arr = d[cname]
                if isinstance(arr, dict) and "__z16__" in arr:
                    import base64
                    import zlib
                    raw = zlib.decompress(base64.b64decode(arr["__z16__"]))
                    f16 = np.frombuffer(raw, dtype=np.float16).reshape(arr["shape"]).astype(np.float32)
                    arr = f16[..., 0] + 1j * f16[..., 1]
                elif isinstance(arr, dict) and "__b64__" in arr:
                    import base64
                    raw = base64.b64decode(arr["__b64__"])
                    f16 = np.frombuffer(raw, dtype=np.float16).reshape(arr["shape"]).astype(np.float32)
                    arr = f16[..., 0] + 1j * f16[..., 1]
                elif isinstance(arr, list):
                    arr = np.asarray(arr[0], dtype=np.float32) + 1j * np.asarray(arr[1], dtype=np.float32)
                getattr(inst, attr).copy_(torch.as_tensor(arr, dtype=torch.complex64, device=dev))
        if "att_meta" in d and isinstance(d["att_meta"], dict):
            am = d["att_meta"]
            if "theta" in am and len(am["theta"]) == len(inst._att_axes):
                inst._att_theta = np.asarray(am["theta"], dtype=np.float32)
            if "sharp" in am:
                inst._att_sharp = float(am["sharp"])
            if "r_base" in am:
                inst._att_r_base = float(am["r_base"])
            if "meta_plasticity" in am:
                inst._meta_plasticity = float(am["meta_plasticity"])
            if "updates" in am:
                inst._att_updates = int(am["updates"])
        inst._ME_tot = inst._water(inst.ME)
        inst._MA_tot = inst._water(inst.MA)
        inst._MK_tot = inst._water(inst.MK)
        inst._mk_active = bool((inst._MK_tot.abs() > 0).any())
        inst._mc_active = bool((inst.MC.abs() > 0).any())
        inst._mm_active = bool((inst.MM.abs() > 0).any())
        inst._mr_active = bool((inst.MR.abs() > 0).any())
        inst._restructure()
        return inst
