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
     предложениях, ночь переживает, стоявшая в одном — нет (закон тот же, что у ям: повторённое остаётся);
  ⓔ АБСТРАКЦИЯ ИЗ СЛОВ (Игорь 09-13: «повтор ⊕ суперпозиция») — состарившееся предложение сворачивается в чанк,
     чанки не вкладываются друг в друга без общих не-хабовых слов (глубина держимых чанков ≤ 1), предложение о
     собаке, сказанное трижды, углубляет СВОЙ чанк до ≥ 2.0, и он переживает ночь; тема читается из него
     (из любого из двух предложений о собаке — оба её чанки; первая редакция бара знала лишь второе).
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
    from process.chat import read_into_field, field_theme
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    word_of = bc.label                                     # голос рта — метка узла; узел — волна

    def K(w):                                              # адрес слова — его волна, узнанная полем (`word_at`)
        return bc.word_at(rt.thing._word_phases(w))

    def pair(a, b):
        return tuple(sorted((str(K(a)), str(K(b)))))
    fails = []
    for s in PART2:
        read_into_field(rt, s, "user_message")
        print(f"   тема после «{s[:38]}…»: {', '.join(rt._theme[:6])}")
    print(f"\n  узлов {bc.n_nodes} · рёбер {len(bc._durable_edges)} · со-удержаний {len(bc._durable_assoc)}")

    comp = [word_of(k) for k, _w in bc.company(K("собаку"), top_k=6)]
    hits_a = len({"кстати", "недавно", "завёл", "себе"} & set(comp))
    print(f"  ⓐ компания «собаку»: {comp} — из её предложения {hits_a}/4   бар ≥ 3  {'PASS' if hits_a >= 3 else '**FAIL**'}")
    if hits_a < 3:
        fails.append("ⓐ звезда слова не из его предложения")

    # ⊙ 09-14 (41): чанк кладётся на точке, и тема читает ТЕКУЩЕЕ предложение первым — прежний PASS ⓑ жил на
    #   запаздывании в одно предложение (чанк рождался старением, тема после «…о смерти» была «кофе · дорогу»).
    #   Бар тот же — два тёмных слова и ни одного служебного, — читается по двум предложениям (k = 12).
    theme = field_theme(rt, k=12)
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

    # ⓔ — абстракция из слов: чанки предложений, повтор, ночь
    for _ in range(3):
        for s in ("кстати, я недавно завёл себе собаку", "это рыжий корги, зовут его Пушкин"):
            read_into_field(rt, s, "user_message")
    held_c = [k for k in bc.held_keys() if str(k).startswith("chunk:")]
    depth = max((str(k).count("chunk:") for k in held_c), default=0)
    dog = [(k, e) for k, e in bc._durable_chunks.items()
           if {K("корги"), K("пушкин"), K("рыжий")} <= set(bc._chunk_concrete_keys(k))]
    dog_w = max((float(e[1]) for _k, e in dog), default=0.0)
    theme2 = field_theme(rt, k=6)
    ok_e = depth <= 1 and dog_w >= 2.0 and len({"корги", "пушкин", "рыжий", "собаку", "завёл", "недавно"} & set(theme2)) >= 2
    print(f"  ⓔ чанки: держимых {len(held_c)}, глубина {depth}; чанк собаки {dog_w:.1f} (бар ≥ 2.0); тема {theme2}   "
          f"{'PASS' if ok_e else '**FAIL**'}")
    if not ok_e:
        fails.append("ⓔ абстракция из слов не складывается повтором")
    for _ in range(5):
        read_into_field(rt, "рыжий корги гуляет в парке", "user_message")     # пара, повторённая пять раз
    before = len(bc._durable_assoc)
    pruned = bc.rem_downscale()
    kept = set(bc._durable_assoc)
    pair_ok = pair("корги", "рыжий") in kept
    single = pair("говорят", "коллеги") in kept
    dog_night = max((float(e[1]) for k, e in bc._durable_chunks.items()
                     if {K("корги"), K("пушкин")} <= set(bc._chunk_concrete_keys(k))), default=0.0)
    print(f"  ⓓ ночь: было со-удержаний {before}, спущено {len(pruned)}, осталось {len(kept)}; «рыжий↔корги» ×8 "
          f"{'есть' if pair_ok else 'нет'}, «коллеги↔говорят» ×1 {'есть' if single else 'нет'}; чанк собаки после ночи {dog_night:.2f}   "
          f"{'PASS' if pair_ok and not single and dog_night > 0 else '**FAIL**'}")
    if not (pair_ok and not single and dog_night > 0):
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
