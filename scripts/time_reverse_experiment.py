"""Time-reverse encoding experiment — время как content-addressable ключ.

Идея (V1 эксперимент, воспроизведён на V2 components):
  1. Слова ингестятся в PhaseMemory в РАЗНОЕ время суток/недели. Каждый
     snapshot тегается timewave-сигнатурой момента (circadian/ultradian/
     infradian phases).
  2. ОБРАТНОЕ кодирование: берём ПРОШЛЫЙ момент (вчера 9 утра, среда вечер),
     кодируем его через TimeWaves → 3-d phase signature.
  3. Этой сигнатурой пробим PhaseMemory через circular_similarity.
  4. Достаём слова — резонируют ли «утренние» слова с утренним ключом?

Демонстрирует: момент времени САМ ПО СЕБЕ является адресом в память.
Circadian phase ≈ час суток. Похожие часы → похожие фазы → резонанс.

Run: python tools/time_reverse_experiment.py (from repo root)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows console = cp1251 by default — force UTF-8 для Cyrillic + arrows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from core.phase_memory import PhaseMemory, circular_similarity
from core.timewaves import TimeWaves

DAY = 86400.0
HOUR = 3600.0


def time_signature(week_offset_seconds: float) -> np.ndarray:
    """Encode момент (week-relative seconds) → 3-d timewave phase signature."""
    tw = TimeWaves(sync_to_now=False)
    tw.t_seconds = float(week_offset_seconds)
    return tw.phases()


def phase_proximity(a: np.ndarray, b: np.ndarray) -> float:
    """Правильная метрика близости фаз: mean(cos(Δ)) ∈ [-1, 1].

    Пик при Δ→0 per channel (моменты реально близки). В отличие от
    circular_similarity = |⟨e^iΔ⟩| которая shift-invariant (меряет
    когерентность дельты, не близость) — для времени это неверно.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    return float(np.cos(a - b).mean())


def moment(day_idx: int, hour: float) -> float:
    """Week-relative seconds для day_idx (0=Пн) + hour-of-day."""
    return day_idx * DAY + hour * HOUR


DAY_NAMES = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def fmt(week_secs: float) -> str:
    d = int(week_secs // DAY) % 7
    h = (week_secs % DAY) / HOUR
    return f"{DAY_NAMES[d]} {int(h):02d}:{int((h % 1) * 60):02d}"


def main() -> None:
    rng = np.random.default_rng(42)
    mem = PhaseMemory(max_values=600, merge_threshold=0.999)  # 200 × 3-d sigs · near-no-merge

    # ── 1. Ингест слов в разное время ────────────────────────────────────
    # Каждое слово ассоциировано с моментом. Tag = timewave signature.
    corpus = [
        # (day, hour, word)
        (0, 7.0, "кофе"),       (0, 7.5, "рассвет"),    (0, 8.0, "зарядка"),
        (1, 7.2, "овсянка"),    (1, 8.1, "пробежка"),
        (2, 7.8, "тишина-утра"),
        (0, 13.0, "обед"),      (0, 14.0, "созвон"),    (1, 13.5, "суп"),
        (2, 14.2, "дедлайн"),   (3, 13.8, "прогулка-днём"),
        (0, 22.0, "книга"),     (0, 23.0, "сон"),       (1, 22.5, "сериал"),
        (2, 21.8, "чай-вечер"), (3, 23.2, "темнота"),   (4, 22.1, "усталость"),
    ]
    print("=" * 64)
    print("ИНГЕСТ — слова закодированы с timewave-сигнатурой их момента")
    print("=" * 64)
    for day, hour, word in corpus:
        ms = moment(day, hour)
        sig = time_signature(ms)
        # храним: 3-d timewave signature как phases, слово в context
        mem.add(sig, ts=ms, context={"text": word, "source": "time_exp",
                                      "moment": fmt(ms)})
    print(f"  {len(mem)} snapshots stored "
          f"(corpus={len(corpus)} — без merge, каждое слово отдельно)\n")

    # ── 2. ОБРАТНОЕ кодирование — пробим прошлые моменты ──────────────────
    probes = [
        ("Вчерашнее утро (Чт 07:30)",  moment(3, 7.5)),
        ("Прошлый полдень (Вт 13:30)", moment(1, 13.5)),
        ("Поздний вечер (Ср 23:00)",   moment(2, 23.0)),
        ("Утро выходного (Сб 08:00)",  moment(5, 8.0)),
    ]

    print("=" * 64)
    print("ОБРАТНОЕ КОДИРОВАНИЕ — момент времени → phase → достаём слова")
    print("=" * 64)
    print("Сравнение двух метрик: circular_similarity (V1, shift-invariant)")
    print("vs phase_proximity = mean(cos Δ) (правильная для времени).\n")
    snaps = list(mem._snapshots)
    for label, ms in probes:
        probe = time_signature(ms)
        # circular_similarity ranking (как V1 reverse_recall)
        cs = sorted(
            ((circular_similarity(probe, s.phases), s) for s in snaps),
            key=lambda x: -x[0],
        )[:3]
        # phase_proximity ranking (правильная)
        pp = sorted(
            ((phase_proximity(probe, s.phases), s) for s in snaps),
            key=lambda x: -x[0],
        )[:3]
        print(f"🕐 {label}")
        cs_str = " · ".join(f"«{s.context['text']}» {v:.2f}" for v, s in cs)
        pp_str = " · ".join(f"«{s.context['text']}» {v:.2f}" for v, s in pp)
        print(f"   circular_sim : {cs_str}")
        print(f"   phase_proxim : {pp_str}\n")

    # ── 3. Контроль: метрики на парах моментов ──────────────────────────
    print("=" * 64)
    print("МЕТРИКИ НА ПАРАХ МОМЕНТОВ — circular_sim vs phase_proximity")
    print("=" * 64)
    pairs = [
        ("Пн 07:00", "Чт 07:00", moment(0, 7), moment(3, 7), "разные дни, тот же час"),
        ("Пн 07:00", "Пн 07:30", moment(0, 7), moment(0, 7.5), "почти тот же момент"),
        ("Пн 07:00", "Пн 14:00", moment(0, 7), moment(0, 14), "утро vs день"),
        ("Пн 07:00", "Пн 22:00", moment(0, 7), moment(0, 22), "утро vs ночь"),
    ]
    for la, lb, ma, mb, note in pairs:
        a, b = time_signature(ma), time_signature(mb)
        cs = circular_similarity(a, b)
        pp = phase_proximity(a, b)
        print(f"  {la} ↔ {lb}  ({note})")
        print(f"     circular_sim={cs:.3f}   phase_proximity={pp:+.3f}")

    print("\n" + "=" * 64)
    print("ВЫВОД ЭКСПЕРИМЕНТА")
    print("=" * 64)
    print("""  ⚠ circular_similarity = |⟨e^iΔ⟩| — SHIFT-INVARIANT. Меряет
    когерентность вектора дельт, не близость моментов. Два далёких
    времени матчатся если их Δ-вектор однороден. Для retrieval по
    времени это НЕВЕРНАЯ метрика → «утро» вытащило «книга 22:00».

  ✓ phase_proximity = mean(cos Δ) — пик при Δ→0 per channel.
    Реально близкие моменты → высокий score. «Почти тот же момент»
    даёт ~1.0, «утро vs ночь» — низкий/отрицательный.

  • V1 reverse_recall использовал circular_similarity на 64-unit
    resonator phases — там усреднение по 64 каналам сглаживало
    артефакт. На 3-d timewave probe он вылезает наружу.

  • Время КАК ключ работает — но retrieval-метрику для timewave-
    канала надо брать cos-proximity, не circular_similarity.

  • V3 takeaway: WaveBridge.find_resonant register для timewave-
    source должен использовать phase_proximity. Семантические 8-d
    snapshots — оставить circular_similarity (там shift-инвариантность
    осмысленна: «та же мысль, сдвинутая фаза»).""")


if __name__ == "__main__":
    main()
