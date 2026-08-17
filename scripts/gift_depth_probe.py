"""gift_depth — КТО ЕЩЁ КОРМИТ ОРГАН ДАРОВОЙ ГЛУБИНОЙ. Гейт, а не отчёт.

⊗⊗⊗⊗ ПОВОД (Игорь 08-17): «вычисти даровую глубину отовсюду, чтобы по умолчанию была стерео и не
думать об этом, просто уже 10 раз натыкались, что не вычищена до конца». Рецидив не случаен и не про
невнимательность: `depths.npy` лежит у КАЖДОЙ записи, а `frames_right.npy` — не у каждой, поэтому
«взять то, что есть» всегда короче, чем «спросить, есть ли пара». Правило жило в голове, а не в коде.
⇒ Пусть о нём думает прибор.

## ЧЕМ ЭТО НЕ ЯВЛЯЕТСЯ

⚠ Это СТАТИЧЕСКАЯ перепись по исходникам, а не прогон. Она отвечает на «кто ПРОСИТ даровую», а не на
«кому она доехала» — второе ловит объявление в самой `Recording.depth`, печатающее себя на прогоне.
Два прибора, два класса, оба нужны: этот виден без запуска, тот — только на живом.

## ЧТО СЧИТАЕТСЯ НАРУШЕНИЕМ

Скрипт берёт глубину из записи И подаёт её органу, ХОТЯ у записи есть второй глаз. Тогда орган
судится вдвое успешнее, чем он есть: мерено 08-17 на одной и той же трассе —

    уверенность канала 0.983 (даровая) против 0.757 (пара)
    найдено            51.0% (даровая) против 21.8% (пара)

⊙ Не нарушение: брать даровую как ЭТАЛОН МИРА (судить ею), если на вход органу идёт пара. Отличаются
они тем, попадает ли величина в `feed_*`/`see_*`, поэтому смотрится именно это.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/gift_depth_probe.py
"""
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

#: подача органу: сюда величина попадает как ВОСПРИЯТИЕ, а не как судья
_FEED = re.compile(r"\b(feed_video_frame|feed_visual_field|feed_frame|feed_image|see_object|"
                   r"see_place|_segment_objects)\s*\(")
#: даровая глубина: из записи, в любом из принятых видов
_GIFT = re.compile(r"(depths\.npy|\.depth\(|rec\.depth|nearness\s*\()")
#: правильный путь — им подача уже решена
_OK = re.compile(r"feed_kwargs\s*\(")


def _stereo_sets():
    """Записи, у которых ЕСТЬ второй глаз — то есть где даровая уже не оправдана нехваткой данных."""
    out = set()
    md = os.path.join(_ROOT, "media")
    if not os.path.isdir(md):
        return out
    for d in sorted(os.listdir(md)):
        if os.path.exists(os.path.join(md, d, "frames_right.npy")):
            out.add(d)
    return out


def main() -> int:
    stereo = _stereo_sets()
    bad, ok, judge_only = [], [], []
    for fn in sorted(os.listdir(_HERE)):
        if not fn.endswith(".py") or fn == os.path.basename(__file__):
            continue
        src = open(os.path.join(_HERE, fn), encoding="utf-8", errors="replace").read()
        if not _GIFT.search(src):
            continue
        if _OK.search(src):
            ok.append(fn)
            continue
        # ⊙ Подача органу ищется В ТЕХ ЖЕ СТРОКАХ, где просится глубина: «где-то в файле есть
        # `feed_*`» ловило бы и тех, кто честно судит даровой, а кормит парой.
        hit = [k for k, ln in enumerate(src.splitlines(), 1)
               if _FEED.search(ln) and ("depth" in ln or "nearness" in ln)]
        (bad if hit else judge_only).append((fn, hit[:3]))

    print()
    print(f"gift_depth · записей со ВТОРЫМ ГЛАЗОМ: {len(stereo)} "
          f"({', '.join(sorted(stereo)) if stereo else '—'})")
    print(f"⊙ через `feed_kwargs` (выбор сделан за них): {len(ok)}")
    print(f"⊙ берут даровую ТОЛЬКО как эталон мира, органу не подают: {len(judge_only)}")
    print()
    if bad:
        print(f"⊗ ПОДАЮТ ОРГАНУ ДАРОВУЮ ГЛУБИНУ — {len(bad)}:")
        for fn, hit in bad:
            print(f"    {fn:<42} строки {hit}")
        print()
        print("⊗ **FAIL** — на этих пробах орган судится вдвое успешнее, чем он есть.")
        print("  Лечится одной строкой: `rec.feed_kwargs(i)` вместо `depth=rec.depth(i)`,")
        print("  НО ТОЛЬКО У ТЕХ, КТО ИДЁТ ЧЕРЕЗ `feed_video_frame`.")
        print()
        print("⊗⊗⊗⊗ И ВОТ ПОЧЕМУ ЭТО НЕ ЛЕЧИТСЯ ОДНИМ ПРОХОДОМ ПО СПИСКУ (найдено 08-17):")
        print("     `feed_visual_field` НЕ ПРИНИМАЕТ второго глаза вовсе — у ГЛАЗА ВОСПРИЯТИЯ нет")
        print("     способа ЗАРАБОТАТЬ глубину, он берёт её готовой снаружи. То есть даровая там не")
        print("     небрежность вызывающего, а УСТРОЙСТВО ВХОДА: пока у него нет пары, всякая проба")
        print("     через него обязана быть даровой, и `conf` у неё вырождается в единицу.")
        print("  ⇒ Это не «поправить 19 вызовов», а «у второго входа нет стерео» — один пункт.")
        return 1
    print("⊙ ДАРОВОЙ ГЛУБИНЫ НА ВХОДЕ ОРГАНА НЕТ.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
