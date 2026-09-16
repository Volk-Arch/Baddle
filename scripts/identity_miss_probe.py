"""identity_miss_probe — ③: СКОЛЬКО ПРОМАХА ПРОЩАЕТ ЛИЧНОСТЬ ВЕЩИ, И ГДЕ ЖИВЁТ ЕЁ ХРУПКОСТЬ.

Игорь 09-06: «мне не нравится, что промах в 1° не прощает. У человека инвариантно к этому всему».
Прежде чем строить, спросить у органа: вид вещи есть `unit(env)` — модуль спектра энергии ПО КОЛЬЦАМ
на каждой спице (сдвиг по кольцам = масштаб, прощён; поворот по спицам НАМЕРЕННО не прощён — Ь/Ъ);
промах взгляда не есть сдвиг ни по одной оси лог-полярной сетки, прощать его нечем ПО ПОСТРОЕНИЮ.
Клетка глуха к сдвигу до своей σ (перенос живёт до размера клетки, `docs/eye.md` §5): у фовеи 0.09…
0.3°, у буквы в 4° из центра — кольца 0…9 шириной ≤ 0.63°. Значит ни одна клетка, накрывшая букву из
центра, промаха в 1° не переживает. У зверя терпимость покупается ВЫШЕ V1 — пулом по положению в
масштабе ЧАСТЕЙ вещи (буква читается на ~3 циклах на букву) и непрерывностью во времени (та же вещь
через саккады — Li & DiCarlo). Здесь мерится, где это место в ЭТОМ тракте.

⚠ ПРЕ-РЕГИСТРАЦИЯ (до прогона). Карточка 512 при 90°, буква 4° (18 px), взгляд прямо; промах = сдвиг
буквы на целые пиксели (PIL глиф на дробные координаты не кладёт): 1 px = 0.22°.
  ⓐ КРИВАЯ. 33 ямы от вида шрифта A из центра (учитель, одна яма на букву, читается путём этажа —
     ядром вещей, судится ЯМА). Вопрос: тот же шрифт при промахе ε и шрифт B ⊕ масштаб 1.15 при промахе ε,
     8 направлений. Жду: свой шрифт 100% при 0, ниже 50% между 0.3° и 0.7°; чужой ~85% при 0, ~6% к 1°.
     Рядом — сырое чтение (ближайший по cos на `unit(env)`) той же кривой: проекция этажа её не
     обязана менять.
  ⓑ ПОЛОСА. Та же личность, но взятая по ОДНОЙ полосе колец (`_BAND_EDGES`: фовея 0…1.44°, окрест
     1.44…9.8°, периферия), сырым чтением. Жду: фовея различает при 0 и мертва к 0.45°; окрест
     терпит ~1°, но различает хуже (видит из центра только край буквы); периферия — ничего.
  ⓒ СБОКУ. Буква на D° от взгляда (предсаккадный/периферийный вид), D ∈ {0, 2, 4, 6, 8}; ямы от A при
     том же D, вопрос B при том же D ⊕ промах ε. Жду: при D = 4…6° терпимость к 1° высока (σ клеток
     1.2…1.8° ≥ ε), различение при ε = 0 ниже потолка (клеток ~9 × 8 ориентаций). Это цена
     «терпимость × различение» как функция масштаба сетчатки на вещи.
  ⓓ ЧИСЛО ВИДОВ. Ямы из n ∈ {1, 2, 4, 8, 16} видов A при случайных промахах ≤ 0.9° (разброс прибытия
     09-03: 0.84°); вопрос B ⊕ 1.15 при случайном промахе ≤ 0.9°, 4 вопроса на букву. Читается двумя
     способами: ПО ЧЛЕНАМ (как этаж: max cos) и ПО СУПЕРПОЗИЦИИ (cos к сумме фазоров членов — пул по
     видам, сумма СРЕДСТВ, не ответов). Жду: по членам растёт с n и выходит на полку ниже 85%; если
     суперпозиция бьёт члены при n ≥ 4 — терпимый читатель есть пул по видам, а не ближайший вид.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/identity_miss_probe.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye, _BAND_EDGES, focal_px                       # noqa: E402
from eye_probe import ALPHA, CARD, FOV, FONT_A, FONT_B, card, key_height  # noqa: E402

SCALE = 1.15
PX = (0, 1, 2, 3, 4, 6, 9)                     # промах в пикселях карточки
DIRS = 8
BANDS = {"фовея": (_BAND_EDGES[0], _BAND_EDGES[1]), "окрест": (_BAND_EDGES[1], _BAND_EDGES[2]),
         "периферия": (_BAND_EDGES[2], _BAND_EDGES[3])}


def unit(v):
    v = np.asarray(v, dtype=float).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def env_band(z, a, b):
    """Та же личность, что `Sight.env`, но по кольцам [a, b): модуль спектра энергии вдоль колец."""
    return unit(np.abs(np.fft.rfft(np.abs(z[a:b]), axis=0)).ravel())


class Looker:
    """Один взгляд на карточку, кэш по (буква, шрифт, сдвиг)."""

    def __init__(self):
        self.eye = Eye()
        self.h = key_height(self.eye)
        self.f = focal_px(FOV, CARD)
        self._c = {}

    def sight(self, ch, font, dx=0, dy=0, scale=1.0):
        k = (ch, font, int(dx), int(dy), float(scale))
        s = self._c.get(k)
        if s is None:
            s = self._c[k] = self.eye.look(card(ch, font, self.h, dx=int(dx), dy=int(dy), scale=scale), fov_deg=FOV)
        return s

    def deg(self, px):
        return float(np.degrees(np.arctan(px / self.f)))


def read_key(rt, view) -> "str | None":
    """Куда осел бы этот вид в ядре вещей (`ThingField.read`) — то же чтение, каким его читает осмотр
    (`ThingFloor._read_dug`), без рытья. → «t{n}» или None."""
    w, _share, _ev, _hit = rt.thing._things.read([view])
    return None if w is None else f"t{w}"


def offsets(px, n=DIRS):
    if px == 0:
        return [(0, 0)]
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n
        out.append((int(round(px * np.cos(a))), int(round(px * np.sin(a)))))
    return out


def nn_read(bank: dict, q) -> str:
    """Сырое чтение: ближайший член по cos на единичных векторах; `bank` = {буква: [виды]}."""
    best, sc = None, -2.0
    for ch, views in bank.items():
        for v in views:
            o = float(np.dot(v, q))
            if o > sc:
                best, sc = ch, o
    return best


def main():
    from api.runtime import Runtime
    L = Looker()
    rt = Runtime()
    view = lambda s: unit(s.env)                                            # noqa: E731 — цвет на сером нули

    # ── ⓐ КРИВАЯ ───────────────────────────────────────────────────────────────
    key_of = {ch: rt.thing.see_thing([view(L.sight(ch, FONT_A))], float(i), label=ch)["key"]
              for i, ch in enumerate(ALPHA)}   # судится яма; часы осмотра — счёт карточек
    raw_bank = {ch: [view(L.sight(ch, FONT_A))] for ch in ALPHA}
    print("=" * 96)
    print(f"③ ЛИЧНОСТЬ ПРИ ПРОМАХЕ — {len(ALPHA)} букв 4° ({L.h} px), 33 ямы от шрифта A из центра, "
          f"{DIRS} направлений")
    print("  ⓐ узнавание против ям (путём этажа | сырым cos):")
    print("       промах      свой шрифт A            чужой B ⊕ 1.15")
    curve = {}
    for px in PX:
        hits = {"A": [0, 0], "B": [0, 0]}
        n = 0
        for ch in ALPHA:
            for dx, dy in offsets(px):
                for tag, font, sc in (("A", FONT_A, 1.0), ("B", FONT_B, SCALE)):
                    v = view(L.sight(ch, font, dx, dy, sc))
                    hits[tag][0] += int(read_key(rt, v) == key_of[ch])
                    hits[tag][1] += int(nn_read(raw_bank, v) == ch)
                n += 1
        curve[px] = {t: (hits[t][0] / n, hits[t][1] / n) for t in hits}
        print(f"       {L.deg(px):4.2f}°      {curve[px]['A'][0]:5.0%} | {curve[px]['A'][1]:5.0%}"
              f"            {curve[px]['B'][0]:5.0%} | {curve[px]['B'][1]:5.0%}")

    # ── ⓑ ПОЛОСА ───────────────────────────────────────────────────────────────
    print("  ⓑ та же личность по ОДНОЙ полосе колец, сырым cos, чужой шрифт (свой в скобках):")
    hdr = "       полоса        " + "".join(f"{L.deg(px):>6.2f}° " for px in (0, 2, 4, 9))
    print(hdr)
    for name, (a, b) in BANDS.items():
        bank = {ch: [env_band(L.sight(ch, FONT_A).z, a, b)] for ch in ALPHA}
        row = []
        for px in (0, 2, 4, 9):
            hb = ha = n = 0
            for ch in ALPHA:
                for dx, dy in offsets(px):
                    hb += int(nn_read(bank, env_band(L.sight(ch, FONT_B, dx, dy, SCALE).z, a, b)) == ch)
                    ha += int(nn_read(bank, env_band(L.sight(ch, FONT_A, dx, dy).z, a, b)) == ch)
                    n += 1
            row.append(f"{hb / n:4.0%}({ha / n:3.0%})")
        edge = L.eye._angles()[1]
        print(f"       {name:<10} {np.degrees(edge[a]):5.2f}…{np.degrees(edge[b]):5.2f}°  " + " ".join(row))

    # ── ⓒ СБОКУ ────────────────────────────────────────────────────────────────
    print("  ⓒ буква на D° от взгляда (вправо), ямы A при том же D, вопрос B ⊕ 1.15 при том же D ⊕ промах:")
    print("       D            " + "".join(f"{L.deg(px):>6.2f}° " for px in (0, 2, 4, 9)))
    for D in (0.0, 2.0, 4.0, 6.0, 8.0):
        ox = int(round(L.f * np.tan(np.radians(D))))
        bank = {ch: [view(L.sight(ch, FONT_A, ox, 0))] for ch in ALPHA}
        row = []
        for px in (0, 2, 4, 9):
            hb = n = 0
            for ch in ALPHA:
                for dx, dy in offsets(px):
                    hb += int(nn_read(bank, view(L.sight(ch, FONT_B, ox + dx, dy, SCALE))) == ch)
                    n += 1
            row.append(f"{hb / n:6.0%}")
        print(f"       {D:3.0f}° ({ox:2d} px)     " + " ".join(row))

    # ── ⓓ ЧИСЛО ВИДОВ ──────────────────────────────────────────────────────────
    print("  ⓓ ямы из n видов A при случайных промахах ≤ 0.9°, вопрос B ⊕ 1.15 при промахе ≤ 0.9° (×4):")
    print("       n видов     по членам (max cos)   по суперпозиции (cos к сумме)   путём этажа")
    rng = np.random.default_rng(6)
    R = 4                                                                   # px ≈ 0.9°

    def rand_off():
        while True:
            dx, dy = rng.integers(-R, R + 1, size=2)
            if dx * dx + dy * dy <= R * R:
                return int(dx), int(dy)

    queries = {ch: [rand_off() for _ in range(4)] for ch in ALPHA}
    for n_views in (1, 2, 4, 8, 16):
        rt.thing._things = None                                                   # свежий этаж вещей
        bank, comp, keys = {}, {}, {}
        for i_ch, ch in enumerate(ALPHA):
            vs = [view(L.sight(ch, FONT_A, *rand_off())) for _ in range(n_views)]
            bank[ch] = vs
            comp[ch] = unit(np.sum(vs, axis=0))
            t0 = float(i_ch * n_views)                                                # часы осмотра — счёт карточек
            keys[ch] = rt.thing.see_thing([vs[0]], t0, label=ch)["key"]              # «да» учителя — той же ямой
            for k, v in enumerate(vs[1:], 1):
                rt.thing._things.dig([v], t0 + k, same=int(keys[ch][1:]))
        hm = hs = hf = m = 0
        for ch in ALPHA:
            for dx, dy in queries[ch]:
                q = view(L.sight(ch, FONT_B, dx, dy, SCALE))
                hm += int(nn_read(bank, q) == ch)
                hs += int(max(comp, key=lambda c: float(np.dot(comp[c], q))) == ch)
                hf += int(read_key(rt, q) == keys[ch])
                m += 1
        print(f"       {n_views:3d}            {hm / m:5.0%}                  {hs / m:5.0%}"
              f"                        {hf / m:5.0%}")
    print("=" * 96)


if __name__ == "__main__":
    main()
