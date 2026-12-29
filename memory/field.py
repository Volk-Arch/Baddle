"""Среда мысли (`WaveCore` / `BeliefCore`) — состояние на 10D золотом квазикристалле Z[τ]¹⁰ БЕЗ матриц синапсов M×M.

Все долговременные связи («раньше» `ME`, со-удержание `MA`, со-возбуждение и контекст места `MK`) хранятся в
локальных комплексных связях 10D кристалла `(LADDER, n, k)` — фиксированный объём VRAM, 0 матриц `cap × cap`!
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from house.device import torch_device
from house.laws import TWO_PI
from memory import echo, timewaves
from memory.core import (_AREAS, _GRAIN_EPS, BODY, CHUNK, GRAIN_S, HALF_SATURATED, K_BONDS, LADDER, N_UNITS, OTHER, PLACE,  # noqa: F401
                         TAU_S, THING, WORD, Core, grain_edge, grain_of, grain_weights)
from memory.crystal import EYE, SKIN, Resonator, clock, lattice as _crystal_lattice

#: состояние строки — вещественные · комплексные волны (n)
_ROWS = ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull", "lvl", "span", "wt", "place_wt")
_WAVES = ("Z", "lex")
#: активность — гаснет при пробуждении; прочее — память
_ACTIVE = ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull")


class Exposure(NamedTuple):
    row: int
    start: int
    end: int
    wave: object
    dream: bool
    stream: str | None
    derived: bool = False  # cortical readout of an already measured exposure
    window: tuple[float, float] | None = None  # exact visual edges in grain units
    continued: bool = False

    def fraction(self, k):
        if self.window is None:
            return 1.
        start, end = self.window
        return max(0., min(end, k + 1) - max(start, k))


class Light(NamedTuple):
    wave: object
    start: int
    end: int
    level: float
    spatial: bool
    window: tuple[float, float]


class BeliefCore(Core):
    """Волновая среда на 10D золотом квазикристалле Z[τ]¹⁰ (по умолчанию n = 16 384 узлов, 96 связей/узел → 1 572 864 связей)."""

    def __init__(self, n_units: int = N_UNITS, seed: int = 42, k_bonds: int = K_BONDS,
                 *, coupled=True, sites=None, polar=True):
        self.n, self._seed = int(n_units), int(seed)
        self.polar = polar
        kb = int(k_bonds)
        self._lat = _crystal_lattice(self.n, kb, GRAIN_S)
        self._row: dict[str, int] = {}
        self._key_at: list = []
        self._free: list = []
        self._labels: dict[str, str] = {}
        self._use_labels: bool = True                              # False → игнорировать _labels, читать только из MC_ph
        self._cortex = None                                        # слухо-моторная кора (фонемный декодер при пустых/выкл _labels)
        self._echoes = {}
        self._scene = {}
        self._views = {}
        self._view_link = {}
        self._spectral: dict[int, int] = {}
        self._changed: set[int] = set()
        self._born = 0
        self._k = 0
        self._src: list[Exposure] = []
        self._aff: list = []
        self._light = []
        self._light_hops = {}
        self._incident = []
        self._last: dict = {}
        self._stale, self._ax, self._Zc, self._geo = True, None, None, None
        self._skin_hops = {}
        self._skin_rows = set()
        self._ax_buf, self._zc_buf = None, None
        self._forecast = self._pending = self._absorbed = self._heat = None
        self.holding_loss = self.confirmed_energy = self.return_energy = 0.
        self.release_motion()
        self._front = None
        self._imprint = None
        self._imprint_ladder = self._imprint_tot = None
        self._optical_range = slice(0, 0)
        self._rp_cache: dict = {}
        self.Z = None
        self._alloc_tensors(64)
        torch, dev = torch_device()
        self.medium = Resonator(self._lat, sites, unit=np.sqrt(self.n), coupled=coupled)
        if self.medium.sites.ndim != 2 or self.medium.sites.shape[0] != 3:
            raise ValueError("Expected contacts for eye, ear and skin")
        self._advance = torch.as_tensor(clock(self.n), device=dev)
        self.H_play = None
        self.H_goal = None
        # MM выделяется с первой моторной записью на той же лестнице, что ME, MA и MK.
        # Одна пара комплексных компонент на направленном ребре каждого уровня.
        # MA и ME остаются представлениями для чтения и прежнего формата снимка.
        self._sensory, self._sensory_tot = self._new_trace(2)
        self.MA, self.ME = self._sensory.unbind(1)
        self._MA_tot, self._ME_tot = self._sensory_tot.unbind(0)
        self.MK, self._MK_tot = self._new_trace()
        self.MP = torch.zeros_like(self._lat.past, dtype=torch.complex64)
        # Фраза, правило, моторная проба и её подкрепление возникают при первой записи.
        self.MC = self.MR = self.MM = self._MM_tot = self._EM = None
        self._motor_rng = np.random.default_rng(self._seed + 77)
        self._motor_coupling = None
        self._motor_at = None
        self._motor_wave = torch.zeros_like(self.H)
        self._mk_active = False
        self._capacity = torch.as_tensor(2.0 ** np.arange(LADDER), dtype=torch.float32, device=dev)
        self._deep = None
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
    @property
    def H(self):
        return self.medium.field

    def last_input(self, row: int):
        """Свежая фаза входа до усреднения в строке памяти, без воспроизведения."""
        return next((e.wave for e in reversed(self._src) if e.row == row and not e.dream), None)

    def input(self, area: int, wave, t0: float, t1: float, onset: bool = True, key: "str | None" = None,
              label: "str | None" = None, replay: bool = False,
              stream: str | None = None, *, derived=False) -> str:
        visual = area == THING and not replay and wave is not None
        if visual and not (np.isfinite(t0) and np.isfinite(t1) and t0 < t1):
            raise ValueError("Expected a positive visual exposure")
        now = self._driving(area)
        zin = None if wave is None else self._z(wave)
        # Внезапный разрыв вида при удержании без саккады (перекрытие чужим объектом):
        # сворачиваем прошлый след чистым и начинаем новый вход, не смешивая две истории.
        if visual and not onset and now is not None:
            r_now = self._r(now)
            edge = grain_edge(t0)
            ref = next((e.wave for e in reversed(self._src) if e.row == r_now
                        and e.window is not None and e.window[1] <= edge + _GRAIN_EPS), self.Z[r_now])
            if float((ref.conj() @ zin).real / self.n) <= HALF_SATURATED:
                onset = True
        if not onset and now is not None:
            k = now
        else:
            if key is None and area != PLACE:
                k = self._coherent(area, wave, 0)
            else:
                if key is None:
                    k = self._recruit(_AREAS[area], wave)
                elif key in self:
                    k = self._key(key)
                else:
                    k = key
                    self._alloc(k, wave)
            if label and self._use_labels:
                self._labels.setdefault(k, str(label))
            self._last[area] = k
        # Поток разделяет последовательности слов. Одинаковый вид имеет одну экспозицию.
        if visual:
            # Adjacent pictures can share a grain. Keep both phases in
            # temporal order, with one onset for the whole fixation.
            r = self._r(k)
            start, end = max(self._k, grain_of(t0)), -grain_of(-t1)
            if end > start:
                window = grain_edge(t0), grain_edge(t1)
                self._src = [e for e in self._src if e.row != r or (e.end > self._k and e.window != window)]
                self._src.append(Exposure(r, start, end, zin, False, None, derived, window, not onset and now == k))
                if not float(self.span[r]) > 0.:
                    self.span[r] = t1 - t0
        else:
            self._sound(k, wave, t0, t1, replay, stream if area == WORD else None, onset, derived)
        return k

    def incident(self, wave, strength: float, stream=None, *, fresh=None) -> None:
        """След R на следующее зерно. Ухо может передать и приток без предыдущего хвоста."""
        if strength > 0:
            self._incident.append((wave, strength, stream, fresh))

    def optical_basis(self, shape, spatial=False):
        """Соседние лучи меняют фазу одной волны. Одномерные пробы не задают апертуру."""
        grid = tuple(shape) if self.polar and len(shape) == 2 + int(spatial) else None
        return self.prepare(int(np.prod(shape)), spatial=spatial, grid=grid)

    def _eye_contact(self, current, spatial):
        torch, dev = torch_device()
        field = torch.as_tensor(current, dtype=self.H.dtype, device=dev).flatten()
        projector = torch.as_tensor(self.optical_basis(np.shape(current), spatial), device=dev)
        return self.medium.wire(self._cue(projector @ field), EYE)

    def _eye_mode(self, z):
        # Preserve the envelope after neighbouring waves interfere. Only
        # the whole band has a measured amplitude, not each lattice site.
        return self._cue(self._lat.gather(z))

    def optical_changes(self, change, spatial):
        """Changes on the common aperture, in the same basis as the exposure."""
        for band, delta in enumerate((change, spatial)):
            if delta is not None and (level := float(np.linalg.norm(delta))):
                yield level * self._eye_mode(self._eye_contact(delta, bool(band)))

    def retina(self, current, t0, t1, *, spatial=False):
        """Магно на контакте глаза. Проектор переносит обе квадратуры
        одной матрицей. Амплитуда остаётся у входа, как у кожи и уха.
        У тока нет ключа вещи и записи в словаре сборок."""
        a = float(np.linalg.norm(current))
        if not a:
            return
        z = self._eye_contact(current, spatial)
        window = grain_edge(t0), grain_edge(t1)
        for k, weight in grain_weights(t0, t1, 1):
            if k >= self._k:
                self._light.append(Light(z, k, k+1, a * float(weight[0]), spatial, window))

    def retinal_return(self, change):
        """Совпадение прогноза MM и измеренного изменения тока в клетках глаза.

        Сопряжённый перенос через те же связи и тот же проектор, что на входе.
        Сверяем знак и обе квадратуры. Клетка без изменения света молчит.
        Это локальное чтение для глаза, без повторной записи в кристалл.
        """
        return self.optical_return(change, None)[0]

    def optical_return(self, change, spatial):
        """One power budget across retinal motion and head-centred contrast."""
        if self._motion_unmet is None:
            return None, None
        measured = {band: x for band, x in enumerate((change, spatial)) if x is not None and np.any(x)}
        if not measured:
            return None, None
        torch, dev = torch_device()
        # Прогноз именно до обучения на этом кадре. Его совпавшая часть
        # важна для пространственной локализации даже после вычитания.
        prior = self._gather_back(self._matched + self._motion_unmet)
        prior = self.medium.wire(prior, EYE, adjoint=True)
        matches = {}
        power = 0.
        for band, x in measured.items():
            dz = torch.as_tensor(x, dtype=prior.dtype, device=dev).flatten()
            R = torch.as_tensor(self.optical_basis(x.shape, bool(band)), device=dev)
            back = (prior.conj() @ R) / (self.n * np.sqrt(2.))
            same = ((dz * back).real - dz.abs() * self._floor(prior)).clamp_min(0)
            matches[band] = same.reshape(x.shape)
            power = power + dz.abs().square().sum() + back.abs().square().sum()
        result = [None, None]
        for band, same in matches.items():
            result[band] = (2 * same / power.clamp_min(1e-12)).cpu().numpy()
        return tuple(result)

    def spatial_response(self, shape, *, paired=False):
        """Return the unresolved optical power to its own angular receptors.

        A negative contrast and a positive contrast excite the same location.
        This is a receptive field, not an image added to the afferents.
        """
        rest = self.expectation()
        if rest is None:
            return None
        torch, dev = torch_device()
        R = torch.as_tensor(self.optical_basis(shape, True), device=dev)
        rest = self.medium.wire(rest, EYE, adjoint=True)
        back = (rest.conj() @ R) / (self.n * np.sqrt(2.))
        # Общая и разностная светлота пары, затем обе квадратуры цветности.
        local = back.reshape(shape)
        components = torch.view_as_real(local).flatten(-2)
        if not paired:
            components = components[..., [0, 2, 3]]
        return (components.abs() - self._floor(rest)).clamp_min(0).square().sum(-1).cpu().numpy()

    def feel(self, key: str, wave, t0: float, t1: float, a: float, *, elastic=False) -> None:
        """Растяжение упругого рецептора и его противодействие живут один интервал."""
        r = self._r(key) if key in self else self._alloc(str(key), wave, skin=True)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        self._aff.append([r, k0, max(k0 + 1, int(round(float(t1) / GRAIN_S))),
                          elastic, min(float(np.sqrt(self.n)), max(0.0, float(a)))])

    @property
    def H_echo(self):
        return sum((wave for (_, floor), (_, _, wave, _) in self._echoes.items() if floor == 1), self.H * 0)

    def wrap(self, floor: int, stream: str | None = None) -> "str | None":
        return echo.close(self, stream, floor)

    def wake_at(self, t: float, slept: float = 0.0) -> None:
        if slept > 0.0:
            self._fold_views(list(self._views))
            self._age(slept)
            self._consolidate_imprint(slept)
            timewaves.relax_imprint(self._imprint, slept / TAU_S)
        self._k = grain_of(t)
        self._src, self._aff, self._last = [], [], {}
        self._forecast = self._pending = self._absorbed = self._heat = None
        self.holding_loss = self.confirmed_energy = self.return_energy = 0.
        self.release_motion()
        self._light.clear()
        self._light_hops.clear()
        self._incident.clear()
        self._front = None
        self._optical_range = slice(0, 0)
        self._echoes.clear()
        self._scene.clear()
        self._view_link.clear()
        self.H.zero_()
        self.H_play = None
        self.clear_goal()
        self._EM = None
        self._motor_wave = self.H.new_zeros(self.H.shape)
        for name in _ACTIVE:
            getattr(self, name).zero_()

    def now(self):
        from memory.readings import Now
        return Now(self)

    # ── законы входа ──
    def _same_phase(self, score):
        """Совпадение фазы с точностью до флуктуаций поля."""
        return float(score) > 1 - 1 / np.sqrt(2 * self.n)

    def _coherent(self, area, phases, floor):
        m = self._m
        if m:
            mask = self.live[:m] & (self.area[:m] == area) & (self.lvl[:m] == floor)
            response = (self.Z[:m] @ self._z(phases).conj()).real / self.n
            score, row = response.masked_fill(~mask, -1).max(0)
            if self._same_phase(score):
                return self._key_at[int(row)]
        return self._recruit(_AREAS[area], phases)

    def _sound(self, key: str, phases, t0: float, t1: float, dream: bool, stream, onset: bool, derived: bool) -> None:
        r = self._r(key)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        k1 = max(k0 + 1, int(round(float(t1) / GRAIN_S)))
        for i, s in enumerate(self._src):
            if (s.row == r and stream == s.stream and dream == s.dream and derived == s.derived
                    and (s.start == k0 or (not onset and s.start < k0 <= s.end))):
                wave = self._z(phases) if phases is not None and s.wave is not None else s.wave
                self._src[i] = s._replace(end=max(s.end, k1), wave=wave)
                return
        self._input(r, phases, k0, k1, dream, stream, derived=derived)

    def _input(self, r: int, phases, k0: int, k1: int, dream: bool, stream=None, *, derived=False) -> None:
        if not float(self.span[r]) > 0.0:
            self.span[r] = (k1 - k0) * GRAIN_S
        self._src = [s for s in self._src if s[0] != r or s[2] >= self._k]
        self._src.append(Exposure(r, k0, k1, None if phases is None else self._z(phases), bool(dream), stream, derived))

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
        new.update({name: torch.zeros((cap, self.n), dtype=torch.complex64, device=dev) for name in _WAVES})
        new["area"] = torch.full((cap,), OTHER, dtype=torch.int64, device=dev)
        new["live"] = torch.zeros(cap, dtype=torch.bool, device=dev)
        for name, t in new.items():
            if k:
                t[:k] = getattr(self, name)
            setattr(self, name, t)
        self._restructure()

    def _alloc(self, key: str, phases, *, skin=False) -> int:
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
        z = self._z(phases)
        if skin and self.medium.basis is not None:
            # The electrode, the assembly it excites and its learned echo
            # must use one basis, including when the assembly fires alone.
            self._skin_rows.add(r)
            z = self.medium.wire(z, SKIN)
        self.Z[r] = z
        self._restructure()
        return r

    def _key(self, key) -> str:
        return str(key)

    def _r(self, key) -> int:
        return self._row[self._key(key)]

    def __contains__(self, key) -> bool:
        return key is not None and self._key(key) in self._row

    def _fold_views(self, rows) -> None:
        # Одновременные экспозиции встречают одно состояние связей.
        delta = None
        for r in rows:
            trace = self._views.pop(r, None)
            if trace is None:
                continue
            current = timewaves.imprint(trace, self._lat)
            delta = current if delta is None else delta + current
            # Причинный переход от начала дуги к её центру и концу в ME.
            link = self._view_link.get(r)
            if link is not None and link[0] is not None and link[2] is not None:
                step_me = min(1.0, float(trace[0]) / TAU_S)
                for target in (link[0], trace[1][0].sgn()):
                    if not self._same_phase((link[2].conj() @ target).real / self.n):
                        self._sense_write(order=self._bond_write(None, link[2], target * step_me))
                # Границы свёрнутой дуги больше не нужны; освобождаем GPU-векторы сразу.
                link[0] = link[2] = None
        if delta is not None:
            # На каждом узле вход замещает только сонаправленную часть старого тока.
            power = delta.abs().square().sum(1, keepdim=True)
            old = (delta.conj() * self._MK_tot).real.sum(1, keepdim=True)
            delta.mul_(1 - old / power.clamp_min(1e-12))
            self.MK[0].add_(delta)
            self._MK_tot.add_(delta)
            self._mk_active = True

    def _release(self, rows) -> None:
        torch, dev = torch_device()
        rows = sorted(set(int(r) for r in rows))
        if not rows:
            return
        self._fold_views(rows)
        for r in rows:
            self._view_link.pop(r, None)
        ix = torch.as_tensor(rows, device=dev)
        for name in _ROWS + _WAVES:
            getattr(self, name)[ix] = 0
        self.live[ix], self.area[ix] = False, OTHER
        row_set = set(rows)
        self._skin_rows.difference_update(row_set)
        self._changed.difference_update(row_set)
        for r in rows:
            self._spectral.pop(r, None)
        for r in rows:
            key, self._key_at[r] = self._key_at[r], None
            self._free.append(r)
            self._row.pop(key)
            self._labels.pop(key, None)
            self._rp_cache.pop(key, None)
        self._last = {a: k for a, k in self._last.items() if k in self}
        self._restructure()

    def _restructure(self) -> None:
        self._stale, self._ax, self._Zc = True, None, None
        self._skin_hops.clear()

    def _recruit(self, kind: str, phases) -> str:
        key = f"{kind}#{self._born}"
        self._born += 1
        self._alloc(key, phases)
        return key

    def _labile(self, r):
        """Остаётся ли опора вне последнего взгляда и собственного эха?"""
        z = self.Z[r]
        if r in self._views:
            exposure = self._views[r][1][0]
            prior = TAU_S * self.lex[r] - exposure
            if (z.conj() @ prior).real / self.n > self._floor(exposure):
                return False
        # Оба хода прямые. Односторонняя запись не может подтвердить себя сопряжением.
        reply = self._bond_read(self._MA_tot, z)
        direct = (z.conj() @ reply).real / self.n
        other = reply - direct * z
        # hop переносит фазу. Возвращаем амплитуду первого плеча перед сравнением мощностей.
        back = self._bond_read(self._MA_tot, other) * (other.norm() * self.x_min)
        support = (z.conj() @ back).real / self.n
        noise = (back.norm() + reply.norm().square() * self.x_min) * (float(np.sqrt(np.log(self.n))) / self.n)
        return bool(support <= direct.square() + noise + self._grain_noise**2)

    def _sweep(self) -> None:
        torch, dev = torch_device()
        m = self._m
        if m == 0:
            return
        busy = (self.x[:m] > 0) | (self.trace[:m] > 0)
        if self._src:
            busy[torch.as_tensor([s[0] for s in self._src if s[0] < m], device=dev, dtype=torch.long)] = True
        idle = self.live[:m] & (self.area[:m] == THING) & ~busy
        self._release(idle.nonzero().flatten().tolist())

    def _flow(self) -> None:
        """Окна времени и прямой вход в поле. Фразы звучат через MC."""
        if not self._stale:
            return
        torch, dev = torch_device()
        m = self._m
        live = self.live[:m].to(self.x.dtype)
        drive = live.clone()
        if self._spectral:
            drive[list(self._spectral)] = 0
        own, above = self._windows()
        self._geo = SimpleNamespace(
            live=live, drive=drive,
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
        own = tau[lv - lo]
        above = tau[(lv - lo + 1).clamp(max=hi - lo)]
        # Этажи речи (фраза/абзац) продлевают след только речевых сборок.
        # Зрительные вещи и телесные контакты не живут внутри 40-секундной фразы,
        # поэтому их след тает за TAU_S и вовремя освобождается в `_sweep()`.
        speech = self._speech()
        return torch.where(speech, own, torch.full_like(own, TAU_S)), torch.where(speech, above, torch.full_like(above, TAU_S))

    def _speech(self):
        m = self._m
        return self.live[:m] & ((self.area[:m] == WORD) | (self.area[:m] == CHUNK))

    def _heft(self, rows):
        self._axes()
        size, ix = self._groups
        span = self.span[:self._m]
        pop = (self.live[:self._m] & (span > 0)).to(span.dtype)
        count = span.new_zeros(size).index_add_(0, ix, pop)
        totals = span.new_zeros(size).index_add_(0, ix, span * pop)
        mean = (totals / count.clamp_min(1.))[ix[rows]]
        return (span[rows] / mean.clamp_min(1e-12)).where(mean > 0, 1.)

    def _inside(self, area: int):
        """У ещё держащегося входа вес мысли — лишь остаток предсказания сверх мира."""
        torch, _ = torch_device()
        m = self._m
        x = self.x[:m] * (self.live[:m] & (self.area[:m] == area))
        if self._forecast is not None:
            ix = x.nonzero().flatten()
            x[ix] = torch.minimum(x[ix], self._response(self._forecast, ix))
        elif self._src:
            x[[r for r, start, *_ in self._src if start < self._k]] = 0
        return x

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
        # Files store phases at the sensor. Taking the angle *after* the
        # reflection would discard the amplitudes of difference modes.
        skin = sorted(self._skin_rows)
        if skin:
            original = self.medium.wire(self.Z[skin], SKIN, adjoint=True)
            ph[skin] = np.angle(original.cpu().numpy())
        lex = self.lex[: self._m].cpu().numpy()
        out = {
            "n_units": self.n, "seed": self._seed, "k_bonds": self._lat.k,
            "contact_basis": int(self.medium.basis is not None),
            "polar_optics": int(self.polar),
            "contact_sites": self.medium.sites.tolist(),
            "skin_rows": [key[r] for r in skin],
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "sums": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows if np.any(lex[r])},
            "labels": {k: v for k, v in self._labels.items() if k in self._row},
            "spectral": {key[r]: height for r, height in self._spectral.items()},
            "born": int(self._born),
            # На CPU numpy() разделяет буфер с живыми связями. Все следы фиксируем на одном зерне.
            **{"crystal_" + name: m.to("cpu", copy=True).numpy() for name in ("ME", "MA", "MK", "MC", "MP", "MM", "MR")
               if (m := getattr(self, name)) is not None},
            "att_meta": {
                "theta": [round(float(v), 6) for v in self._att_theta.tolist()],
                "sharp": round(float(self._att_sharp), 4),
                "r_base": round(float(self._att_r_base), 6),
                "meta_plasticity": round(float(self._meta_plasticity), 4),
                "updates": int(self._att_updates),
            },
            "crystal_MG": self._att_gate.to("cpu", copy=True).numpy(),
            "crystal_area": self.medium.area.to("cpu", copy=True).numpy(),
            "crystal_imprint": None if self._imprint is None else self._imprint.to("cpu", copy=True).numpy(),
            "crystal_imprint_ladder": (
                None if (self._imprint is None or self._imprint_ladder is None
                         or not bool(self._imprint_ladder[1:].any()))
                else self._imprint_ladder.to("cpu", copy=True).numpy()
            ),
        }
        for name, attr in self._VECS:
            v = getattr(self, attr)[: self._m].cpu().numpy()
            out[name] = {key[r]: (int(v[r]) if attr == "lvl" else float(v[r])) for r in rows if v[r] > 0}
        views = [(key[r], trace) for r, trace in self._views.items()]
        if views:
            out["views"] = [[k, t] for k, (t, _) in views]
            out["crystal_views"] = np.stack([v.cpu().numpy() for _, (_, v) in views])
        return out

    def _restore_area(self, values):
        """У физического ребра один след, записанный с двух сторон с разным знаком."""
        torch, dev = torch_device()
        area = torch.as_tensor(values, device=dev)
        if area.shape != self.medium.area.shape or area.is_complex():
            raise ValueError("Повреждена геометрия резонатора")
        area = area.to(self.medium.area)
        active = self._lat.weights != 0
        if not area.isfinite().all() or area[~active].any():
            raise ValueError("Повреждена геометрия резонатора")
        # Ключи только существующих рёбер симметричного H. В таблице
        # соседей ноль бывает и адресом узла, и заполнителем пустого слота.
        i, slot = torch.where(active)
        j = self._lat.neighbors[i, slot]
        keys, order = (i * self.n + j).sort()
        reverse = order[torch.searchsorted(keys, j * self.n + i)]
        forward = area[i, slot]
        backward = -forward[reverse]
        # JSON округляет до шести знаков. Устраняем только погрешность
        # округления, иначе проводимость перестала бы быть эрмитовой.
        if not torch.allclose(forward, backward, atol=1e-6, rtol=1e-5):
            raise ValueError("Нарушена антисимметрия следа резонатора")
        self.medium.area[i, slot] = torch.where(forward == backward, forward, .5 * forward + .5 * backward)

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        basis = d["contact_basis"] if "contact_basis" in d else 0
        if basis not in (0, 1) or (basis and "contact_sites" not in d):
            raise ValueError("Unknown or incomplete contact basis")
        polar = d["polar_optics"] if "polar_optics" in d else 0
        if polar not in (0, 1):
            raise ValueError("Unknown retinal basis")
        inst = cls(n_units=int(d["n_units"]), seed=int(d["seed"]),
                   k_bonds=int(d["k_bonds"]), coupled=bool(basis), sites=d.get("contact_sites"), polar=bool(polar))
        torch, dev = torch_device()
        if "crystal_area" in d:
            inst._restore_area(d["crystal_area"])
        skin = set(d.get("skin_rows", ()))
        if not skin.issubset(d["nodes"]) or (skin and not basis):
            raise ValueError("Inconsistent skin wiring")
        for k, ph in d["nodes"].items():
            inst._alloc(str(k), ph, skin=k in skin)
        row = inst._row
        inst._spectral = {row[k]: int(v) for k, v in d["spectral"].items()}
        for name, attr in cls._VECS:
            if name in d:
                for k, v in d[name].items():
                    getattr(inst, attr)[row[str(k)]] = float(v)
        for k, (re, im) in d["sums"].items():
            inst.lex[row[str(k)]] = torch.as_tensor(np.asarray(re) + 1j * np.asarray(im), dtype=torch.complex64, device=dev)
            inst._changed.add(row[str(k)])
        inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
        inst._born = int(d["born"])
        for cname, attr in (("crystal_views", "_views"), ("crystal_ME", "ME"), ("crystal_MA", "MA"), ("crystal_MK", "MK"),
                            ("crystal_MC", "MC"), ("crystal_MP", "MP"), ("crystal_MM", "MM"), ("crystal_MR", "MR"),
                            ("crystal_MG", "_att_gate"), ("crystal_imprint", "_imprint"),
                            ("crystal_imprint_ladder", "_imprint_ladder")):
            if cname in d and d[cname] is not None:
                arr = d[cname]
                if isinstance(arr, dict) and "__z16__" in arr:
                    import base64
                    import zlib
                    raw = zlib.decompress(base64.b64decode(arr["__z16__"]))
                    f16 = np.frombuffer(raw, dtype=np.float16).reshape(arr["shape"]).astype(np.float32)
                    arr = f16[..., 0] + 1j * f16[..., 1]
                if attr == "_views":
                    for (k, t), v in zip(d["views"], arr, strict=True):
                        inst._views[row[k]] = float(t), torch.tensor(v, dtype=torch.complex64, device=dev)
                elif attr == "_imprint":
                    arr = np.asarray(arr)
                    if (arr.shape != (3, inst.n, inst._lat.k)
                            or not np.iscomplexobj(arr) or not np.isfinite(arr).all()):
                        raise ValueError("Invalid crystal_imprint")
                    inst._imprint = torch.tensor(arr, dtype=torch.complex64, device=dev)
                    inst._imprint_ladder, inst._imprint_tot = inst._new_trace()
                    inst._imprint_ladder[0].copy_(inst._imprint[0])
                    inst._imprint_tot.copy_(inst._imprint[0])
                elif attr == "_imprint_ladder":
                    if inst._imprint is None:
                        continue
                    arr = np.asarray(arr)
                    if (arr.shape != inst.ME.shape
                            or not np.iscomplexobj(arr) or not np.isfinite(arr).all()):
                        raise ValueError("Invalid crystal_imprint_ladder")
                    inst._imprint_ladder.copy_(torch.as_tensor(arr, dtype=torch.complex64, device=dev))
                    inst._imprint_ladder[0].copy_(inst._imprint[0])
                    inst._imprint_tot.copy_(inst._water(inst._imprint_ladder))
                elif attr == "MM":
                    arr = np.asarray(arr)
                    if (arr.shape not in (inst.ME.shape, inst.ME.shape[1:])
                            or not np.iscomplexobj(arr) or not np.isfinite(arr).all()):
                        raise ValueError("Invalid crystal_MM")
                    inst.MM, inst._MM_tot = inst._new_trace()
                    # v18 stored a single plane. Its full weight is available immediately.
                    dst = inst.MM[0] if arr.ndim == 2 else inst.MM
                    dst.copy_(torch.as_tensor(arr, device=dev))
                elif attr in ("MC", "MR"):
                    setattr(inst, attr, torch.tensor(arr, dtype=torch.complex64, device=dev))
                else:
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
        inst._refresh()
        if inst._spectral and inst.MC is None:
            inst.MC = torch.zeros_like(inst._MA_tot)
        inst._restructure()
        return inst
