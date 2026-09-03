"""vision_loop_probe — ДОХОДИТ ЛИ УВИДЕННАЯ ВЕЩЬ ДО ПОЛЯ МЫШЛЕНИЯ, И ЧЕМ ИМЕННО.

⭐⭐⭐⭐⭐ ВОПРОС ИГОРЯ, ИЗ КОТОРОГО ВЫВЕДЕН ВЕСЬ ЭТАЖ ВЕЩИ (08-31): «мышление при подаче
определённого портрета должно выдать слово, а не хранить в зрении слова ещё. Это как механизм
шестерёнок: если зрение крутанулось вот так, шестерёнка слов выдала вот это.»

⊗⊗ ЧТО ЭТА ПРОБА СУДИЛА ПРЕЖДЕ И ПОЧЕМУ ЭТОГО БОЛЬШЕ НЕТ. Она сравнивала два маршрута замыкания:
[1] эмерджентный — сырая фаза в слот, STDP свяжет; [2] «мост» — поза-инвариантная огибающая узнаёт
СЛОВО, и слово зажигает семантику. Побеждал [2], и он же был дефектом: зрение узнавало слово,
прогоняло его через ТЕКСТОВЫЙ кодировщик и клало эмбеддинг в слот СМЫСЛА. То есть коре НАЗЫВАЛИ
ответ словами — шестерёнки не были сцеплены, между ними сидел переводчик. Мерено следствие:
в мышление от зрения входили 27 каналов «что где вокруг меня» и НИ ОДНОГО «что это».

⊙ ТЕПЕРЬ ЗАМЫКАНИЕ ДРУГОЕ, И НОВОГО КАНАЛА ОНО НЕ ЗАВОДИТ: осевшая вещь садится узлом в ОБЩЕЕ
ядро (`substrate.belief_core`), портрет которого кора читает каждый тик через слот ВЕРЫ —
64 канала, 34% всего входа. Значит вопрос ставится так:

  ⓐ ДВИГАЕТ ЛИ ВИД ПОРТРЕТ ВЕРЫ ВООБЩЕ — иначе провода нет, как не было и до сего дня.
  ⓑ ДВИГАЕТ ЛИ ЕГО ПО-РАЗНОМУ РАЗНЫМИ ВЕЩАМИ. Соперник честен и силён: тот же портрет после
    ВТОРОГО взгляда на ТУ ЖЕ вещь. Если разные вещи расходятся не сильнее, чем одна и та же с
    собой, канал несёт «я посмотрел», а не «я увидел ЭТО».
  ⓒ И ЧИТАЕТСЯ ЛИ ИМЯ С ОСЕВШЕГО, а не хранится в зрении: `chunk_name` у безымянной вещи обязан
    отдавать `None`, а у названной — слово учителя.

⚠ БАР ЗАДОМ НАПЕРЁД: если гипотеза верна, ⓑ РАСТЁТ. Печатается расхождение портретов, а не «доля
успехов»: величина сравнивается с величиной своего же соперника.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/vision_loop_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np                                                        # noqa: E402

from eye_probe import ALPHA, FONT_A, card, key_height                     # noqa: E402
from adapters.eye import Eye                                              # noqa: E402

# ⚠ ГЕЙТ БЕЗ МОЩНОСТИ ЕСТЬ МНЕНИЕ: шесть вещей дают 15 пар, и разность тонула в своей же ошибке
# (0.0091 против бара 0.0096). Десять дают 45 — столько, чтобы вопрос МОГ получить ответ.
N_THINGS = 10


def rgb(a):
    return np.repeat(a[:, :, None], 3, axis=2).astype(np.uint8)


def belief_slot(rt) -> np.ndarray:
    """ПОРТРЕТ ВЕРЫ ГЛАЗАМИ КОРЫ — ровно те каналы, которые она читает, и ровно тем адаптером."""
    from adapters.phase_belief import encode_portrait
    hp = rt.substrate.belief_core.held_portrait()
    a, b = rt.CORTICAL_BELIEF_SLOTS
    return np.asarray(encode_portrait(hp[0] if hp else None, b - a), dtype=float)


def spread(x: np.ndarray, y: np.ndarray) -> float:
    """РАСХОЖДЕНИЕ ДВУХ ПОРТРЕТОВ ∈ [0,1] — фазовое, потому что портрет есть фазы."""
    if x.size == 0 or x.size != y.size:
        return 0.0
    return float((1.0 - np.cos(x - y)).mean() / 2.0)


def main():
    from api.runtime import Runtime
    rt = Runtime()
    eye = Eye()
    h = key_height(eye)
    things = list(ALPHA[:N_THINGS])
    cards = {c: rgb(card(c, FONT_A, h)) for c in things}

    print("=" * 78)
    print(f"ДОХОДИТ ЛИ УВИДЕННОЕ ДО ПОЛЯ МЫШЛЕНИЯ — {N_THINGS} вещей, слот ВЕРЫ "
          f"{rt.CORTICAL_BELIEF_SLOTS[1] - rt.CORTICAL_BELIEF_SLOTS[0]} каналов")

    # ── учим: каждая вещь названа учителем ──────────────────────────────────
    for c in things:
        rt.feed_image(cards[c], label=c)
    tv = getattr(rt, "_thing_views", None)
    nm = getattr(rt, "_thing_names", None) or {}
    n_things = len(tv._durable_chunks) if tv is not None else 0
    named = sum(1 for k in (tv._durable_chunks if tv is not None else {}) if nm.get(k))

    # ── ⓐ двигает ли вид портрет ВООБЩЕ ─────────────────────────────────────
    # ⚠ СПРАШИВАТЬ НАДО У ХОЛОДНОГО СУБСТРАТА. Первая редакция мерила на УЖЕ УЧЕНОМ: портрет
    #   держал эту самую вещь с обучения, второй взгляд не двигал ничего, и я записал живому
    #   проводу «его нет». Соперник, который не может выиграть, — в судье, а не в органе.
    from api.runtime import Runtime as _RT
    cold = _RT()
    before = belief_slot(cold)
    cold.feed_image(cards[things[0]], label=things[0])
    moved = spread(before, belief_slot(cold))

    # ── ⓑ по-разному ли разными вещами (соперник — та же вещь дважды) ────────
    diff, same = [], []
    for i, a in enumerate(things):
        rt.feed_image(cards[a])
        pa = belief_slot(rt)
        rt.feed_image(cards[a])
        same.append(spread(pa, belief_slot(rt)))          # СОПЕРНИК: та же вещь второй раз
        for b in things[i + 1:]:
            rt.feed_image(cards[b])
            diff.append(spread(pa, belief_slot(rt)))       # другая вещь

    d, s = float(np.mean(diff or [0.0])), float(np.mean(same or [0.0]))
    sed = float(np.std(diff or [0.0])) / max(1.0, np.sqrt(len(diff) or 1))

    # ── ⓒ читается ли имя, и живёт ли безымянное ────────────────────────────
    _env = rt._visual_features(rgb(card("Ю", FONT_A, h)))["envelope"]
    _u = rt.see_thing([_env])                              # НИКТО не назвал — осмотр без слова
    rt.publish_thing(_u.get("key"))
    nm = getattr(rt, "_thing_names", None) or {}
    unnamed = [k for k in (tv._durable_chunks if tv is not None else {}) if not nm.get(k)]
    # ⊙ СЛОВО ЧИТАЕТСЯ ШЕСТЕРЁНКОЙ, А НЕ ИЗ СЛОВАРЯ: один направленный шаг по `W_asym` общего ядра от
    #   узла вещи (`thing_word`). У названной вещи ребро есть и слово следует; у безымянной ребра
    #   нет и мышление отдаёт пустоту.
    gear = []
    for c in things:
        rt.feed_image(cards[c], label=c)                   # вещь видна — ребро вещь → слово посажено
        _k = getattr(rt, "_thing_last", None)
        gear.append(rt.thing_word(_k)[0] == c)
    _u = rt.see_thing([_env]); rt.publish_thing(_u.get("key"))
    empty_word, empty_ov = rt.thing_word(_u.get("key"))

    print("-" * 78)
    print(f"ⓐ вид ДВИГАЕТ портрет веры на                {moved:.4f}")
    print(f"ⓑ разные вещи расходятся                     {d:.4f} ±{sed:.4f}")
    print(f"   ТА ЖЕ вещь дважды — соперник              {s:.4f}")
    print(f"ⓒ вещей заведено {n_things} · с именем {named} · БЕЗЫМЯННЫХ {len(unnamed)}")
    print(f"   слово ПРОВОРАЧИВАЕТСЯ от вещи по ребру: {sum(gear)}/{len(gear)} · "
          f"у безымянной пустота: {'да' if empty_word is None else '⊗ ' + str(empty_word)} (проекция {empty_ov:.3f})")
    print("-" * 78)
    print("ВЕРДИКТ ⓐ:", "ПРОВОД ЕСТЬ" if moved > 1e-6 else
          "⊗ ВИД НЕ ДОХОДИТ ДО КОРЫ ВОВСЕ")
    print("ВЕРДИКТ ⓑ:", f"НЕСЁТ «ЧТО ЭТО» — {d:.4f} против {s:.4f} у той же вещи"
          if d - s > 2.0 * sed else
          f"⊗ несёт только «я посмотрел» — {d:.4f} против {s:.4f}, разность в пределах ошибки")
    print("ВЕРДИКТ ⓒ:", "БЕЗЫМЯННОЕ ЖИВЁТ и слово ПРОВОРАЧИВАЕТСЯ от осевшего"
          if unnamed and named and sum(gear) >= 0.8 * len(gear) and empty_word is None else
          ("⊗ безымянного нет — яма роется только по слову" if named else
           "⊗ имя не прицепилось вовсе"))
    print("=" * 78)


if __name__ == "__main__":
    main()
