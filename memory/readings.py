"""Чтения среды — СНИМОК МИГА (`BeliefCore.now`): всё, что органы, рот и судьи берут у среды, — одним местом (как у goldlab:
закон и отношение в ядре, остальное выведено). Снимок только читает: держимое, ведомое входами мира, что держит мысль, тему,
голоса, имя вещи, «что за чем», части целого, связь объяснения. Пишут в среду только входы (`BeliefCore.input`, `feel`, `wrap`).
"""
from __future__ import annotations

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_SIGMA, visibility
from memory.core import BODY, CHUNK, LADDER, NAME, PLACE, THING, WORD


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
        return bool(self.bc._inside(area).any())

    def labile(self, key) -> bool:
        """Сборка ещё лабильна — помечена и не захвачена (метка — Frey & Morris 1997); её нет — нет."""
        k = self.key(key)
        return k is not None and float(self.bc.tag[self.bc._row[k]]) > 0.0

    def mass(self) -> float:
        """Волновая масса прожитого на лестнице кристалла (давление сна)."""
        bc = self.bc
        power = sum(bc._noise(m) for m in (bc._ME_tot, bc._MA_tot, bc._MK_tot))
        return float(power.sqrt())

    # ── голос и тема ──
    def label(self, key) -> "str | None":
        bc = self.bc
        k = bc._key(key)
        if k.startswith("имя:") and k in bc._row:
            r_nm = bc._row[k]
            parts = bc._members.get(r_nm)
            if parts:
                best_pt = max(parts.items(), key=lambda pw: pw[1] * (float(bc.x[pw[0]]) + bc.x_min))[0]
                k = bc._key_at[best_pt]
            elif bc._mc_active:
                # Чисто волновое чтение формы лексемы из кристалла `MC` (без `_members`!) с отказом по видности
                torch, _dev = torch_device()
                y_nm = bc._bond_read(bc.MC, bc._row_phase(r_nm))
                w_pop = (bc.live[:bc._m] & (bc.area[:bc._m] == WORD)).nonzero().flatten()
                if w_pop.numel() > 0:
                    sc = (bc.Z[w_pop].conj() @ y_nm).real / bc.n
                    if w_pop.numel() >= 2:
                        top2 = torch.topk(sc, 2)
                        s1, s2 = float(top2.values[0]), float(top2.values[1])
                        if s1 <= 0.0 or visibility(s1, s2) < 0.35:
                            return None
                        k = bc._key_at[int(w_pop[int(top2.indices[0])])]
                    else:
                        if float(sc[0]) <= 0.0:
                            return None
                        k = bc._key_at[int(w_pop[0])]
                else:
                    return None
            else:
                return None
        if bc._use_labels and k in bc._labels:
            return bc._labels[k]
        # Если текстовые ярлыки `_labels` выключены или удалены — расшифровываем волну через фонемный кристалл MC_ph
        if bc._cortex is not None and k in bc._row:
            ipa = bc._cortex.decode_phonemes(bc.Z[bc._row[k]])
            if ipa:
                return f"/{ipa}/"
        return None

    def lexeme_of(self, key) -> "str | None":
        bc = self.bc
        k = self.key(key)
        if k is None:
            return None
        r = bc._row[k]
        best_nm, best_w = None, 0.0
        for wh, parts in bc._members.items():
            if r in parts and wh < bc._m and int(bc.area[wh]) == NAME:
                w = parts[r] * (float(bc.x[wh]) + bc.x_min)
                if w > best_w:
                    best_nm, best_w = bc._key_at[wh], w
        return best_nm

    def voice(self, key) -> "str | None":
        return self.label(self.lexeme_of(key) or key)

    def voices(self, keys) -> list:
        return list(dict.fromkeys(w for k in keys for m in (self.concrete(k) if str(k).startswith("chunk:") else (k,))
                                  for w in [self.voice(m)] if w))

    def star(self) -> list:
        """Волновая ЗВЕЗДА держимого — нативно на 10D кристалле `MA` (0 матриц `M × M`!):
        Каждое слово `i` излучает свою волну соседей из кристалла `y_i = _bond_read(MA, Z_i)`:
          - его полная степень (разброс связей по всему словарю) = `‖y_i‖` (у служебного хаба «не, в, и, а» `‖y_i‖` огромна!);
          - его когерентность внутри текущей держимой темы `w_h` = `Re⟨y_i, w_h⟩ / (‖y_i‖ · ‖w_h‖)` (обратная симметрия:
            читаем `y_h = _bond_read(MA, w_h)` одним вызовом, а `‖y_i‖` через норму его отклика `Re⟨Z_i, y_h⟩` vs степень
            слова, накопленную в `bc.wt` / `deg`!).
        Единый волновой закон без списков стоп-слов: хабы-предлоги имеют высокую общую активность `wt` и короткий звук
        `_heft`, а содержательные слова темы — высокую плотность резонанса `coh / (1 + deg)` внутри держимого `w_h`."""
        bc = self.bc
        m = bc._m
        if m == 0:
            return []
        held = bc.x[:m] + bc.trace[:m]
        h = held.clone()
        bc._flow()
        V_idx = bc._geo.V_idx
        if V_idx.numel() > 0:
            wh, pt = V_idx[0], V_idx[1]
            for _ in range(max(1, int(bc.lvl[:m].max()))):
                nxt = held.clone()
                nxt.index_add_(0, pt, h[wh])
                h = nxt
        rows = (bc.live[:m] & (bc.area[:m] == WORD) & (h > 0)).nonzero().flatten()
        if rows.numel() == 0:
            return []
        torch, _dev = torch_device()
        # 1) Нативный волновой резонанс с держимым облаком w_h через 10D кристалл MA:
        #    За два прогона кристалла считаем `among` (связи соседей между собой, Steyvers & Tenenbaum 2005) нативно на волне!
        #    y1 = MA(w_h) — волна соседей текущей темы;
        #    y2 = MA(y1 / ‖y1‖) — волна соседей соседей (треугольники/кластеры в кристалле!).
        Zr = bc.Z[rows]
        # Взвешиваем облако темы силой звука слова (служебные короткие слова слабее тянут облако)
        heft = bc._heft(rows)
        w_seed = h[rows] * heft
        w_h = (w_seed.to(Zr.dtype)[:, None] * Zr).sum(dim=0)
        y1 = bc._bond_read(bc._MA_tot, w_h)
        y1_norm = torch.linalg.vector_norm(y1).clamp_min(1e-12)
        y2 = bc._bond_read(bc._MA_tot, y1 * (float(np.sqrt(bc.n)) / y1_norm))
        # Резонанс 1-го порядка (прямые связи с темой) и 2-го порядка (замкнутые треугольники внутри кластера темы!)
        around = ((Zr.conj() @ y1).real / bc.n).clamp(min=0.0)
        among = ((Zr.conj() @ y2).real / bc.n).clamp(min=0.0)
        # Степень хаба в прожитой речи — сколько раз слово впитало звук (`wt`): хабы «не, в, и, а» встречаются в десятки раз чаще,
        # а содержательные слова темы имеют высокий кластерный коэффициент `among / (among + around)` и малую общую частоту `wt`!
        deg = bc.wt[rows].clamp(min=0.2)
        cluster = (among + 0.05) / (among + around + 0.10)
        w = h[rows] * cluster * (heft ** 2) / torch.sqrt(deg)
        return _ranked(bc, rows.tolist(), w.tolist())

    def theme(self, k: int = 64) -> list:
        """О чём мысль — голоса звезды держимого, до `k` по убыванию веса; служебное выдаёт себя формой соседства, не списком."""
        return self.voices([key for key, _w in self.star()])[:k]

    # ── граф (читается прямо из волновой памяти 10D кристалла ME[0] через разреженный LCA!) ──
    def after(self, key, area: int, steps: int = 1) -> list:
        bc = self.bc
        k = self.key(key)
        if k is None:
            return []
        m = bc._m
        pop = (bc.live[:m] & (bc.area[:m] == area)).nonzero().flatten()
        if pop.numel() == 0:
            return []
        torch, _dev = torch_device()
        y = bc._bond_read(bc._ME_tot, bc.Z[bc._row[k]])
        for _ in range(max(1, int(steps)) - 1):
            yn = float(torch.linalg.vector_norm(y))
            if yn <= 1e-12:
                return []
            y = bc._bond_read(bc._ME_tot, y * (float(np.sqrt(bc.n)) / yn))
        rows, w = bc._decode_wave(y, pop, floor_min=0.12 if steps <= 1 else 0.05)
        tot = float(w.sum())
        if not tot > 0.0:
            return []
        return [(bc._key_at[int(r)], float(v) / tot) for r, v in zip(rows.tolist(), w.tolist())]

    def explained(self, key) -> tuple:
        bc = self.bc
        k = bc._key(key)
        return (bc._key(bc.link[k][0]), float(bc.link[k][1])) if k in bc.link else (None, 0.0)

    def name_of(self, key) -> tuple:
        """Форма, вызывающая встречный отклик MA у вещи или объясняющего её образца."""
        bc = self.bc
        m = bc._m
        if key not in bc:
            return None, 0.0, False
        words = (bc.live[:m] & (bc.area[:m] == WORD)).nonzero().flatten()
        if not words.numel():
            return None, 0.0, False
        r = bc._r(key)
        peers = (bc.live[:m] & (bc.area[:m] == bc.area[r])).nonzero().flatten()

        def response(i, rows):
            z = bc.Z[i]
            y = bc._bond_read(bc._MA_tot, z)
            return bc._response(bc._residual(z, y), rows)

        for cue, strength in ((key, 1.0), self.explained(key)):
            if cue not in bc or strength <= HALF_SATURATED:
                continue
            i = bc._r(cue)
            peak, j = response(i, words).max(0)
            if not peak > 0:
                continue
            word = int(words[j])
            # Ракурсы одной вещи коррелированы. Повтор того же детектора
            # не меняет пиковую мощность, но менял бы сумму по строкам.
            back = response(word, peers).square()
            power, winner = back.max(0)
            share = strength * float(back[peers == i].sum() / power.clamp_min(1e-12))
            if share > HALF_SATURATED:
                return bc._key_at[word], share, bc._same_view(int(peers[winner]), bc.Z[r])
        return None, 0.0, False

    def provenance(self, key, members=None) -> tuple[dict, dict]:
        """Отклик эпизода на сенсорных сборках и встречный ход от достроенного. Значения — амплитуды."""
        bc = self.bc
        if key not in bc or not bc._mk_active:
            return {}, {}
        torch, _ = torch_device()
        m = bc._m
        area = bc.area[:m]
        pop = bc.live[:m] & ((area == THING) | (area == PLACE) | (area == WORD) | (area == BODY))
        q = bc._row_phase(bc._r(key))
        # Убираем общий ток соседей. Амплитуду восстанавливает мощность остатка адреса.
        u = bc._lat.hop(q)
        edges = u[bc._lat.nbr]
        edges -= edges.mean(1, keepdim=True)
        power = edges.abs().square().mean().clamp_min(1e-12)
        seen = (bc._MK_tot * edges).mean(1)
        inner = bc._bond_read_back(bc._MK_tot, q)
        # Две проекции на сборку. Поправка на число проб по хвосту нормального шума.
        scale = float(np.sqrt(TWO_SIGMA**2 + 2*np.log(2*m))) / (bc.n * np.sqrt(2.))
        score = (bc.Z[:m] @ seen.conj()).real / bc.n
        mental = (bc.Z[:m] @ inner.conj()).real / bc.n
        # Соседний фрагмент может звучать похоже. Для слов нужен также временной отклик MC.
        if members is None:
            members = self.members(key)
        phrase = torch.zeros_like(pop)
        phrase[[bc._r(w) for w in members if w in bc]] = True

        def separate(scores, mask, noise):
            # Второй образ должен звучать и после вычитания более сильного соседа.
            rows = (mask & (scores > noise)).nonzero().flatten()
            if rows.numel() > 1:
                level = scores[rows]
                z = bc.Z[rows]
                overlap = (z @ z.mH).real / bc.n
                echo = (overlap * level).masked_fill(level <= level[:, None], 0).amax(1)
                rows = rows[phrase[rows] | (level - echo > noise.expand_as(scores)[rows])]
            return rows

        noise = seen.norm().clamp_min(bc.n**.5) * scale
        rows = (pop & ((area != WORD) | phrase) & (score > noise)).nonzero().flatten()
        reverse = score.new_zeros(m)
        background = noise.expand_as(score).clone()
        # Обратная проба проводится только для откликнувшихся кандидатов.
        back_scale = float(np.sqrt(TWO_SIGMA**2 + 2*np.log(1 + rows.numel()))) / (bc.n * np.sqrt(2.))
        for r in rows.tolist():
            # Обратный ход от кандидата. Убираем его связь с собой, затем общий ток.
            z = bc.Z[r]
            v = bc._lat.hop(z)[bc._lat.nbr]
            current = bc._MK_tot * z.conj()[:, None]
            current -= (current * v).real.mean() * v.conj()
            current -= current.mean(1, keepdim=True)
            back = bc._scatter_bonds(current) / bc._lat.k
            match = (back @ u).real / bc.n
            # При отсутствии независимого подтверждения MC учитываем корреляцию соседей
            # после hop. Сопряжённый ход возвращает шум к независимым фазам адреса.
            spread = back if phrase[r] else bc._scatter_bonds(back[:, None] * bc._lat.w_hop)
            reverse[r] = match
            background[r] = torch.hypot(noise, spread.norm() * back_scale)
        hits = separate(reverse, reverse > 0, background)
        outer = {bc._key_at[i]: a for i, a in zip(hits.tolist(), (reverse[hits] / power).tolist())}
        other = separate(mental, pop & ~phrase, inner.norm().clamp_min(bc.n**.5) * scale)
        return outer, {bc._key_at[i]: a for i, a in zip(other.tolist(), mental[other].tolist())}

    def enclosing(self, key):
        """Целые, в которых часть поднимает адрес по MP и возвращается в порядке MC."""
        from memory import echo
        bc = self.bc
        key = self.key(key)
        if key is None or not bc._mc_active:
            return
        torch, _ = torch_device()
        r = bc._r(key)
        parents = (bc.live[:bc._m] & (bc.lvl[:bc._m] == bc.lvl[r] + 1)
                   & (bc.area[:bc._m] == CHUNK)).nonzero().flatten().tolist()
        if not parents:
            return
        pulse = bc.Z[r] * bc._row_phase(r)
        response = echo.excite(bc, pulse[None], torch.stack([bc._row_phase(p) for p in parents]))[0]
        for i in response.nonzero().flatten().tolist():
            parent = bc._key_at[parents[i]]
            parts = self.members(parent)
            if key in parts:
                yield parent, parts

    def members(self, key) -> list:
        """Состав услышанного эпизода с повторами. Для старых связок доступно только приближённое чтение."""
        bc = self.bc
        k = self.key(key)
        if k is None:
            return []
        r = bc._row[k]
        if bc._mc_active and str(k).startswith("chunk:"):
            pts = bc.replay_echo(r)
            if pts:
                return [bc._key_at[int(pt)] for pt in pts if pt < bc._m and bc._key_at[int(pt)] is not None]
        parts = bc._members.get(r)
        if not parts:
            return []
        ordered = sorted(parts.items(), key=lambda kv: kv[1])
        return [bc._key_at[int(pt)] for pt, _w in ordered if pt < bc._m and bc._key_at[int(pt)] is not None]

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
