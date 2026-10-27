"""Чтения среды — СНИМОК МИГА (`BeliefCore.now`): всё, что органы, рот и судьи берут у среды, — одним местом (как у goldlab:
закон и отношение в ядре, остальное выведено). Снимок только читает: держимое, ведомое входами мира, что держит мысль, тему,
голоса, имя вещи, «что за чем», части целого, связь объяснения. Пишут в среду только входы (`BeliefCore.input`, `feel`, `wrap`).
"""
from __future__ import annotations

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED
from memory.core import LADDER, NAME, WORD


class Now:
    """Снимок среды `bc` в её час; ключи — живые сборки (влившаяся говорит именем той, в которую влилась)."""

    def __init__(self, bc):
        self.bc = bc
        self.at = bc.lived_to

    # ── держимое ──
    def key(self, key) -> "str | None":
        """Живой ключ сборки | None — её нет."""
        k = self.bc._key(key)
        return k if k in self.bc._row else None

    def held(self) -> list:
        """Держимое — сборки по убыванию присутствия: [(ключ, присутствие)]."""
        bc = self.bc
        rows = (bc.x > 0).nonzero().flatten().cpu().numpy()
        x = bc.x.cpu().numpy()
        return _ranked(bc, rows.tolist(), x[rows].tolist())

    def driven(self, area: int) -> "str | None":
        """Чей вход мира ведёт область сейчас — сборка входа, начавшегося последним из идущих или кончившихся, чья строка
        держится."""
        bc = self.bc
        if not bc._src:
            return None
        torch, dev = torch_device()
        ix = torch.as_tensor([s[0] for s in bc._src], device=dev)
        ar, x = torch.stack((bc.area[ix].to(bc.x.dtype), bc.x[ix])).cpu().numpy()
        on = [s for s, a, xs in zip(bc._src, ar, x) if int(a) == area and s[1] <= bc._k and (bc._k <= s[2] or xs > 0.0)]
        return bc._key_at[max(reversed(on), key=lambda s: s[1])[0]] if on else None

    def minded(self, area: int) -> bool:
        """Держит ли мысль сборку области (поток, не вход мира)."""
        return bool(self.bc._inside(area).numel())

    def labile(self, key) -> bool:
        """Сборка ещё лабильна — помечена и не захвачена (метка — Frey & Morris 1997); её нет — нет."""
        k = self.key(key)
        return k is not None and float(self.bc.tag[self.bc._row[k]]) > 0.0

    def mass(self) -> float:
        """Синаптическая масса — вода во всех сосудах «раньше» и со-удержания, Σ C_k·u_k (день наливает событиями, вытекает
        лишь глубокий конец)."""
        bc = self.bc
        C = torch_device()[0].as_tensor(2.0 ** np.arange(1, LADDER), dtype=bc.E.dtype, device=bc.E.device)
        deep = (bc.Edeep.sum((1, 2)) + bc.Adeep.sum((1, 2))) @ C
        return float(bc.E.sum() + bc.A.sum() + deep)

    # ── голос и тема ──
    def label(self, key) -> "str | None":
        """Голос: слово — сказанное о нём; имя — его форма, что присутствует сейчас поверх выученного (Dell 1986)."""
        bc = self.bc
        k = bc._key(key)
        if k.startswith("имя:") and k in bc._row:
            w = bc.C[bc._row[k]] * (bc.x + bc.x_min)
            k = bc._key_at[int(w.argmax())] if bool((w > 0).any()) else None
        return bc._labels[k] if k in bc._labels else None

    def lexeme_of(self, key) -> "str | None":
        """Имя формы — что присутствует сейчас поверх выученного; нет — None."""
        bc = self.bc
        k = self.key(key)
        if k is None:
            return None
        w = bc.C[:, bc._row[k]] * (bc.area == NAME) * (bc.x + bc.x_min)
        return bc._key_at[int(w.argmax())] if bool((w > 0).any()) else None

    def voice(self, key) -> "str | None":
        """Голос сборки рту: слово — именем своей лексемы, что присутствует сейчас, иначе сказанным о нём; имя — его формой;
        целое, вещь, место, тело — немы (None)."""
        return self.label(self.lexeme_of(key) or key)

    def voices(self, keys) -> list:
        """Голоса сборок по порядку: целое звучит тем, во что разворачивается (поток идёт от целого к частям), немые молчат;
        повтор не говорится дважды."""
        return list(dict.fromkeys(w for k in keys for m in (self.concrete(k) if str(k).startswith("chunk:") else (k,))
                                  for w in [self.voice(m)] if w))

    def star(self) -> list:
        """Звезда — роль слова формой соседства со-удержания (связь соседей между собой против связи с ними — Steyvers &
        Tenenbaum 2005), весом держимого и следа, спущенных к частям, и силы звука. → [(слово, вес)] ↓."""
        bc = self.bc
        V = (bc.C > 0).to(bc.x.dtype)
        held = bc.x + bc.trace
        h = held.clone()
        for _ in range(max(1, int(bc.lvl.max()))):
            h = held + V.T @ h
        rows = (bc.live & (bc.area == WORD) & (h > 0)).nonzero().flatten()
        if rows.numel() == 0:
            return []
        sp = bc._speech().to(bc.A.dtype)
        A = bc.A * sp[:, None] * sp[None, :]
        Ar = A[rows]
        Ah = Ar / Ar.sum(1, keepdim=True).clamp_min(1e-12)
        among, around = ((Ah @ A) * Ah).sum(1), (Ah * Ar).sum(1)
        w = h[rows] * among / (among + around).clamp_min(1e-12) * bc._heft(rows)
        return _ranked(bc, rows.tolist(), w.tolist())

    def theme(self, k: int = 64) -> list:
        """О чём мысль — голоса звезды держимого, до `k` по убыванию веса; служебное выдаёт себя формой соседства, не списком."""
        return self.voices([key for key, _w in self.star()])[:k]

    # ── граф ──
    def after(self, key, area: int) -> list:
        """Что за ней: сборки области `area`, к которым ведёт «раньше», долями. → [(ключ, доля)]."""
        bc = self.bc
        k = self.key(key)
        if k is None:
            return []
        e = bc.E[bc._row[k]] * (bc.live & (bc.area == area))
        tot = float(e.sum())
        idx = e.nonzero().flatten()
        return [(bc._key_at[i], float(w) / tot) for i, w in zip(idx.tolist(), e[idx].tolist())] if tot > 0.0 else []

    def explained(self, key) -> tuple:
        """Что объясняет сборку и какой долей (ближайшее известное); без связи — (None, 0)."""
        bc = self.bc
        k = bc._key(key)
        return (bc._key(bc.link[k][0]), float(bc.link[k][1])) if k in bc.link else (None, 0.0)

    def name_after(self, key) -> tuple:
        """Своё имя сборки — лексема, чьи формы появлялись при ней («раньше» сборка → форма), и её доля. → (имя | None,
        доля)."""
        bc = self.bc
        k = self.key(key)
        if k is None:
            return None, 0.0
        e = bc.E[bc._row[k]] * (bc.live & (bc.area == WORD))
        names = (bc.live & (bc.area == NAME)).nonzero().flatten()
        tot = float(e.sum())
        if not tot > 0.0 or names.numel() == 0:
            return None, 0.0
        sc = (bc.C[names] > 0).to(e.dtype) @ e
        j = int(sc.argmax())
        return bc._key_at[int(names[j])], float(sc[j]) / tot

    def name_of(self, key) -> tuple:
        """Имя вещи: своё — доля выше ½ (сходимость на один аттрактор); своего нет — имя течёт по связи объяснения:
        P(имя | родитель)·e (Игорь 10-22: «примерно знаю, что это»). → (ключ имени | None, доля)."""
        name, share = self.name_after(key)
        k, e, seen = self.bc._key(key), 1.0, {self.bc._key(key)}
        while not share > HALF_SATURATED:
            lead, d = self.explained(k)
            if lead is None or lead in seen:
                break
            k, e = lead, e * d
            seen.add(k)
            name, share = self.name_after(k)
            share *= e
        return (name if share > HALF_SATURATED else None), float(share)

    def members(self, key) -> list:
        """Части целого в порядке звучания (раньше та, чей след при закрытии слабее); пусто у конкретного."""
        bc = self.bc
        k = self.key(key)
        if k is None:
            return []
        w = bc.C[bc._row[k]]
        rows = (w > 0).nonzero().flatten()
        order = np.argsort(w[rows].cpu().numpy(), kind="stable")
        return [bc._key_at[int(i)] for i in rows.cpu().numpy()[order]]

    def concrete(self, key, _seen=None):
        """Конкретные ключи под целым на любой глубине, в порядке разворота; конкретный отдаёт себя."""
        _seen = set() if _seen is None else _seen
        k = self.bc._key(key)
        if k in _seen:
            return {}.keys()
        _seen.add(k)
        parts = self.members(k) if k.startswith(("chunk:", "имя:")) else []
        if not parts:
            return {k: None}.keys()
        out: dict = {}
        for m in parts:
            out.update(dict.fromkeys(self.concrete(m, _seen)))
        return out.keys()

    def phases(self, key) -> "np.ndarray | None":
        """Волна сборки, фазы; её нет — None."""
        from house.laws import TWO_PI
        k = self.key(key)
        return None if k is None else np.angle(self.bc.Z[self.bc._row[k]].cpu().numpy()).astype(float) % TWO_PI


def _ranked(bc, rows, values) -> list:
    """Строки с весами → [(ключ, вес)] по убыванию веса, равные — порядком строк; нулевые — вон."""
    return sorted(((bc._key_at[int(r)], float(v)) for r, v in zip(rows, values) if v > 0.0), key=lambda kv: -kv[1])
