"""theme_probe — есть ли у темы разговора носитель в поле (роадмап 37), без рта и без графа.

Двенадцать реплик собеседника (работа → собака → испанский → смерть) читаются в поле словами. Бар назван до прогона:
  ⓐ ЗВЕЗДА СЛОВА — компания «собаку» по со-удержанию (`company`) состоит из слов её предложений
     (кстати · недавно · завёл · себе), а не из акустических соседей: ≥ 3 из 4 в топ-6;
  ⓑ ТЕМА — `field_theme` (остаток держимого против привычной компании) после всех реплик называет ≥ 2 слова
     из {собаку, корги, пушкин, парке, испанский, кофе, дорогу, смерти} в топ-6 и ни одного служебного
     из {я, и, в, а, не, это, что};
  ⓒ УЗНАВАНИЕ НЕ СТРАДАЕТ — при посаженных со-удержаниях каждое слово из зашумлённого кода (σ 1.0 рад)
     всё ещё узнаётся своим узлом ≥ 0.9 (то же, чем судили коды);
  ⓓ НОЧЬ — вес со-удержания есть доля предложения (1/(n−1)), пол ночи 0.6: пара, стоявшая вместе в пяти
     предложениях, ночь переживает, стоявшая в одном — нет (закон тот же, что у ям: повторённое остаётся).
Run:  python scripts/theme_probe.py        (нужен piper)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np

PART2 = [
    "а теперь давай просто поговорим — расскажу тебе немного про свою жизнь",
    "я последнее время очень много работаю",
    "сижу за компьютером часов по двенадцать в день",
    "сплошные созвоны, задачи и дедлайны",
    "к вечеру совсем выгораю и ничего не хочу",
    "коллеги говорят, что я зря так выкладываюсь",
    "кстати, я недавно завёл себе собаку",
    "это рыжий корги, зовут его Пушкин",
    "теперь каждое утро гуляю с ним в парке",
    "слушай, а ещё я начал учить испанский",
    "уже могу заказать кофе и спросить дорогу",
    "знаешь, в последнее время я часто думаю о смерти",
]
TOPIC = {"собаку", "корги", "пушкин", "парке", "испанский", "кофе", "дорогу", "смерти"}
STOP = {"я", "и", "в", "а", "не", "это", "что"}


def main() -> int:
    from process import piper_voice
    if not piper_voice.available():
        print("  [SKIP] рта нет — piper не установлен")
        return 1
    from api.runtime import Runtime
    from process.chat import read_into_field, field_theme, word_of
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    fails = []
    for s in PART2:
        read_into_field(rt, s, "user_message")
        print(f"   тема после «{s[:38]}…»: {', '.join(rt._theme[:6])}")
    print(f"\n  узлов {bc.n_nodes} · рёбер {len(bc._durable_edges)} · со-удержаний {len(bc._durable_assoc)}")

    comp = [word_of(k) for k, _w in bc.company("слово:собаку", top_k=6)]
    hits_a = len({"кстати", "недавно", "завёл", "себе"} & set(comp))
    print(f"  ⓐ компания «собаку»: {comp} — из её предложения {hits_a}/4   бар ≥ 3  {'PASS' if hits_a >= 3 else '**FAIL**'}")
    if hits_a < 3:
        fails.append("ⓐ звезда слова не из его предложения")

    theme = field_theme(rt, k=6)
    t_hits = len(TOPIC & set(theme))
    t_stop = len(STOP & set(theme))
    ok_b = t_hits >= 2 and t_stop == 0
    print(f"  ⓑ тема: {theme} — темных слов {t_hits}, служебных {t_stop}   бар ≥ 2 и 0  {'PASS' if ok_b else '**FAIL**'}")
    if not ok_b:
        fails.append("ⓑ тема не читается из поля")

    rng = np.random.default_rng(5)
    words = [k for k in bc._link_nodes if k.startswith("слово:")]
    hit = 0
    for k in words:
        c = bc._link_nodes[k]
        noisy = (c + rng.normal(0.0, 1.0, c.shape)) % (2 * np.pi)
        r, _ov = bc.recognize(noisy)
        hit += int(r == k)
    acc = hit / max(1, len(words))
    print(f"  ⓒ узнавание из кода с шумом при со-удержаниях: {acc:.3f} ({hit}/{len(words)})   бар ≥ 0.9  {'PASS' if acc >= 0.9 else '**FAIL**'}")
    if acc < 0.9:
        fails.append("ⓒ со-удержание размывает узлы")

    for _ in range(5):
        read_into_field(rt, "рыжий корги гуляет в парке", "user_message")     # пара, повторённая пять раз
    before = len(bc._durable_assoc)
    pruned = bc.rem_downscale()
    kept = set(bc._durable_assoc)
    pair_ok = ("слово:корги", "слово:рыжий") in kept
    single = ("слово:недавно", "слово:собаку") in kept
    print(f"  ⓓ ночь: было со-удержаний {before}, спущено {len(pruned)}, осталось {len(kept)}; «рыжий↔корги» ×5 "
          f"{'есть' if pair_ok else 'нет'}, «недавно↔собаку» ×1 {'есть' if single else 'нет'}   "
          f"{'PASS' if pair_ok and not single else '**FAIL**'}")
    if not (pair_ok and not single):
        fails.append("ⓓ ночь не отбирает повторённое")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL**")
        for f in fails:
            print(f"    ✗ {f}")
        return 1
    print("  PASS — звезда слова растёт в поле, тема выступает из привычной компании, узлы целы, ночь отбирает.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
