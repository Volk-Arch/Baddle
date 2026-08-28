"""ЧТО ЗВУК ДАЁТ RECALL КНИГИ — может ли фонетика вообще переставить хоть одну пару.

⊙⊙⊙⊙ ВЕЛИЧИНА, КОТОРОЙ ЖИВЁТ ПОТРЕБИТЕЛЬ (названа ДО замера). Кохлеарная фаза входит в recall
РОВНО одной строкой `process/chat.wave_walk`:

    sim = sim * (0.5 + 0.5 * circular_similarity(query_cochlear, phon_arr))

⇒ МНОЖИТЕЛЬ к семантической похожести, и он **только штрафует**: [0.5, 1.0]. Снимок БЕЗ звука
получает ×1.0 всегда; со звуком — от половины. Пометив книгу «слышимой» (08-11), я добавил ей
штраф, которого не было ⇒ мерить надо ранжирование, а не заполненность поля.

## ⊗ ПЕРВАЯ РЕДАКЦИЯ ПРОБЫ МЕРИЛА НЕ ТО — и это записано, чтобы не повторить

Спрашивала «меняется ли РАНГ цели», а запросом брала ТОЧНУЮ ФРАЗУ из книги. Семантика на ней даёт
цели 1.0000 против чужих 0.1486 — цель не могла проиграть ПО ПОСТРОЕНИЮ, и все четыре ячейки
напечатали одинаковый ноль. Соперник, который не может выиграть, только с другой стороны.

## ПРЕ-РЕГИСТРАЦИЯ — сравниваются ДВА МАСШТАБА, а не два прогона

Фонетика МОЖЕТ изменить порядок пары ⟺ её штраф шире семантического зазора между ними:

    |sem_i − sem_j|   <   |mult_i·sem_i − mult_j·sem_j|   ⇒  порядок переставим

  ① РАЗБРОС МНОЖИТЕЛЯ  — сколько «весит» фонетика: max−min по кандидатам.
  ② СЕМАНТИЧЕСКИЕ ЗАЗОРЫ — медиана |sem_i − sem_j| у соседей в топе.
  ③ ПЕРЕСТАНОВКИ        — сколько пар поменялось местами.
  ④ ПОТЕРИ ПОРОГА       — сколько кандидатов штраф выбил из выдачи совсем (порог `wave_walk` 0.20).
  ⑤ СМЕНА ЛИДЕРА        — меняется ли top-1: если нет, ответ не меняется, меняется хвост контекста.

**Бар проговорён:** если фонетика РАБОТАЕТ, перестановок > 0 хотя бы на части запросов. Если ①
систематически МЕНЬШЕ ②, множитель декоративен: он не может изменить исход НИКОГДА, и тогда
«звук ничего не даёт recall» — честный отрицательный ответ, а не недомер.
⊙ Запросы берутся ВОПРОСАМИ по темам книги, не цитатами: цитата решается семантикой одна.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/book_sound_recall_probe.py
"""
from __future__ import annotations

import os
import statistics as st
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

N_SENTENCES = 40
#: ⊗ ПОРОГ БЫЛ ПРИПИСАН НЕ ТОМУ ТРАКТУ. `min_similarity=0.4` (chat.py:519) — это ГРАФОВЫЙ путь
#: `retrieve_similar` по эмбеддингам; `wave_walk` зовётся на 846 БЕЗ параметра, то есть с дефолтом
#: 0.20. На 0.4 книга «не проходила порог» и замер напечатал бы ложное узкое место.
MIN_SIM = 0.20
TOP_K = 12

QUERIES = [
    "как субстрат живёт без пользователя",
    "что происходит с памятью во сне",
    "откуда берётся настроение",
    "чем волна отличается от текста",
    "зачем нужен граф",
]


def main() -> int:
    import numpy as np
    from api.runtime import Runtime
    from core.phase_memory import circular_similarity
    from process.autonomic import run_autonomic
    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM

    src = "probe:sound_recall"
    rt = Runtime(auto_load=False)
    text = open(os.path.join(_ROOT, "docs/how-baddle-works.md"), encoding="utf-8").read()
    rt.ingest_book(text, source=src, max_sentences=N_SENTENCES)
    snaps = [s for s in rt.substrate.phase_memory._snapshots
             if (s.context or {}).get("source") == src]

    #: ⊙ ГЕЙТ НА СОДЕРЖАНИЕ — без звука мерить нечего, пустота читалась бы как «эффекта нет»
    for _ in range(80):
        if all(s.context.get("cochlear_phases") for s in snaps):
            break
        run_autonomic(rt)
    voiced = [s for s in snaps if s.context.get("cochlear_phases")]
    print(f"книжных снимков {len(snaps)} · со звуком {len(voiced)}")
    if len(voiced) < max(3, len(snaps) // 2):
        print("⚠ ПРИБОР ПУСТ: звук не досчитался — мерить нечего")
        return 1

    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
    print(f"\n{'запрос':<34}{'разброс×':>10}{'зазор сем':>11}{'перест.':>9}{'выпало':>8}{'в топе':>8}")
    spreads, gaps, swaps_total, dropped_total, leaders = [], [], 0, 0, []

    for q in QUERIES:
        cursor = np.asarray(adapter.encode(q, rt.text_encoder), dtype=float) % (2 * np.pi)
        qc = np.asarray(rt._cortical_text_adapter.encode(q), dtype=float) % (2 * np.pi)
        rows = []
        for s in voiced:
            sp = np.asarray(s.phases, dtype=float)
            if sp.shape[0] != cursor.shape[0]:
                continue
            sem = float(circular_similarity(cursor, sp))
            pa = np.asarray(s.context["cochlear_phases"], dtype=float)
            mult = 1.0
            if pa.shape == qc.shape:
                mult = 0.5 + 0.5 * float(circular_similarity(qc, pa))
            rows.append((sem, mult, id(s)))
        if len(rows) < 4:
            continue

        rows.sort(key=lambda r: -r[0])
        top = rows[:TOP_K]
        order_a = [r[2] for r in top]                                  # A: без звука (по sem)
        order_b = [r[2] for r in sorted(top, key=lambda r: -r[0] * r[1])]  # B: со звуком
        swaps = sum(1 for i, x in enumerate(order_a) if order_b[i] != x)
        spread = max(r[1] for r in top) - min(r[1] for r in top)
        gap = st.median([abs(top[i][0] - top[i + 1][0]) for i in range(len(top) - 1)])
        in_a = sum(1 for r in rows if r[0] >= MIN_SIM)
        in_b = sum(1 for r in rows if r[0] * r[1] >= MIN_SIM)
        dropped = in_a - in_b
        lead_a = max(rows, key=lambda r: r[0])[2]
        lead_b = max(rows, key=lambda r: r[0] * r[1])[2]
        leaders.append(lead_a != lead_b)
        spreads.append(spread)
        gaps.append(gap)
        swaps_total += swaps
        dropped_total += dropped
        print(f"{q[:32]:<34}{spread:>10.4f}{gap:>11.4f}{swaps:>9}{dropped:>8}{in_a:>8}")

    print(f"\n① разброс множителя (медиана)  {st.median(spreads):.4f}")
    print(f"② семантический зазор (медиана) {st.median(gaps):.4f}")
    print(f"③ перестановок всего            {swaps_total}")
    print(f"④ выбито штрафом из выдачи      {dropped_total}")
    print(f"⑤ лидер сменился                {sum(leaders)} из {len(leaders)} запросов")
    verdict = ("ФОНЕТИКА ШИРЕ ЗАЗОРОВ — переставить может"
               if st.median(spreads) > st.median(gaps) else
               "ФОНЕТИКА УЖЕ ЗАЗОРОВ — исход не меняет")
    print(f"\n⇒ {verdict}; перестановок {swaps_total}, выбито {dropped_total}, "
          f"лидер сменился {sum(leaders)}/{len(leaders)}")
    print("⊙ ГРАНИЦА ЗАМЕРА, ОБЪЯВЛЕННАЯ ЧЕСТНО: мерится СПОСОБНОСТЬ и ЦЕНА, а НЕ польза — был ли")
    print("  выбитый хвост шумом, сказать нечем: судьи «какой фрагмент нужен» у нас нет.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
