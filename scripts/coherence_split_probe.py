"""coherence_split — НЕ РАЗЪЕХАЛИСЬ ЛИ ДВА СЧЁТА ОДНОГО И ТОГО ЖЕ.

⊙⊙⊙⊙ ПОВОД (Игорь 08-01): «нет ли расхождений — один считает одно, второй второе, потом это
сводится, и из-за разницы в обсчётах что-то уезжает: две матрицы стали разными?»

Это самый дорогой класс ошибок, потому что он НЕ ПАДАЕТ. Разъехавшиеся входы дают правдоподобные
числа, счётчики здоровы, гейты зелены — расходится только СОДЕРЖИМОЕ, и заметить это можно лишь
спросив прямо. Один случай уже найден и починен в тот же день: разбор предмета на части
(`_object_parts`) считался ДВАЖДЫ за толстый тик — гранью «структура» и деревом контейнеров для
UI, — и если бы кадр или маска обновились между вызовами, два потребителя свели бы в один адрес
РАЗНЫЕ части одного предмета.

## ЧТО ПРОВЕРЯЕТСЯ (три стыка, каждый — «две вещи, обязанные быть одной»)

**① ШИРИНА СЕТЧАТКИ — ОДНА НА ТИК.** `set_retina` зовут ДВА места (`feed_frame` и `see_object`),
и от неё выводится ВСЁ пиксельное: ядро Gabor, окно приоритета, порог части, диапазон стерео.
Объяви за один тик две разные — и каждая константа станет означать другой УГОЛ, молча.
  · ЗДОРОВО: за тик объявлена одна ширина.
  · БОЛЬНО: две и более ⇒ органы одного тика откалиброваны по-разному.

**② ОДИН ТИК — ОДИН КАДР.** Органы, читающие «текущий кадр», обязаны читать ОДИН И ТОТ ЖЕ объект.
Разные тождества значат, что кто-то работает на кадре, которого остальные уже не видят.
  · ЗДОРОВО: одно тождество кадра на тик (плюс, законно, ПРЕДЫДУЩИЙ у парных органов).
  · БОЛЬНО: три и более ⇒ у кого-то свой источник.

**③ ЧИСТАЯ ФУНКЦИЯ, ЗВАННАЯ ДВАЖДЫ, ОТВЕТИЛА РАЗНОЕ.** Для функций от (кадр, маска) сверяется:
если входы ТОЖДЕСТВЕННЫ, выход обязан совпасть бит в бит. Несовпадение значит скрытое состояние.
  · ⚠ Это ловит не только разъезд входов, но и недетерминизм внутри (kmeans без сида и т.п.).

⚠ Проба ничего не чинит и ничего не предполагает: она печатает НАЙДЕННОЕ и падает кодом 1.
⚠ Тождество — по `id` с удержанием ссылки в пределах тика (адрес переиспользуется после сборки).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/coherence_split_probe.py
     CS_TICKS — тиков (умолчание 8)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

TICKS = int(os.environ.get("CS_TICKS", 8))

from utils.determinism import pin  # noqa: E402

pin()

WIDTHS: list = []          # ширины, объявленные за тик
FRAMES: dict = defaultdict(set)   # орган → тождества кадров, которые он видел за тик
KEEP: list = []
PURE: dict = {}            # (имя, id входов) → выход, для сверки повторного вызова
IMPURE: list = []          # найденные несовпадения


def _keep(x):
    KEEP.append(x)
    return id(x)


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    print("=" * 88)

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    import adapters.phase_visual as pv
    import process.video as vid

    # ① каждая объявленная ширина
    _sr = pv.set_retina

    def set_retina(w):
        WIDTHS.append(int(w))
        return _sr(w)
    pv.set_retina = set_retina
    vid_sr = getattr(vid, "set_retina", None)

    # ② какой кадр видел орган
    def watch(mod, name, label, argi=0):
        fn = getattr(mod, name, None)
        if fn is None:
            return

        def w(*a, **kw):
            if len(a) > argi and isinstance(a[argi], np.ndarray):
                FRAMES[label].add(_keep(a[argi]))
            return fn(*a, **kw)
        setattr(mod, name, w)

    for nm, lb in (("_looming", "надвигание"), ("_egomotion", "эгодвижение"),
                   ("_ground_flow", "поток пола")):    # ⊗ `_global_scale` снят 08-05: зум читается
    #                                                    радиальной компонентой поля движения
        watch(vid, nm, lb, argi=1)          # у парных берём ТЕКУЩИЙ (второй) кадр
    # ⚠ `look` НЕ включаем: он законно зовётся и на кадре, и на глубине, и на семантике — разные
    # тождества там НОРМА, а не расхождение. Первая редакция этой пробы свалила их в одну кучу и
    # выдала «7 кадров за тик» — то есть прибор соврал ровно в том классе, который ищет.
    # Сверяются ЧЕТЫРЕ парных органа: у каждого второй аргумент — ТЕКУЩИЙ кадр, и он обязан быть
    # у всех один.

    # ③ чистые функции от (кадр, маска)
    def purity(mod, name):
        fn = getattr(mod, name)

        def w(frame, mask, *a, **kw):
            out = fn(frame, mask, *a, **kw)
            key = (name, id(frame), id(mask))
            KEEP.append(frame); KEEP.append(mask)
            if key in PURE:
                prev = PURE[key]
                same = all(np.array_equal(np.asarray(x), np.asarray(y))
                           for x, y in zip(np.atleast_1d(prev), np.atleast_1d(out)))
                if not same:
                    IMPURE.append(name)
            else:
                PURE[key] = out
            return out
        setattr(mod, name, w)

    for nm in ("_shape_signature", "_mask_chroma", "_object_texture"):
        f = getattr(vid, nm, None)
        if f is not None and nm != "_shape_signature":     # у силуэта один аргумент
            purity(vid, nm)

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(lights=[], city=True, seed=2)
    steer = throttle = 0.0
    per_tick = []
    for i in range(TICKS):
        world.step(0.06, steer=steer, throttle=throttle)
        WIDTHS.clear(); FRAMES.clear(); KEEP.clear(); PURE.clear()
        # ⚠ ДОВОДЫ ФИЛЬТРУЮТСЯ ПО СИГНАТУРЕ — приём дома. Он же и ОПАСЕН: исчезнувший
        #   довод выбрасывается МОЛЧА, и проба идёт зелёной без своего входа. Здесь это
        #   безвредно (нужен сам ТИК), но там, где довод и есть вопрос, — гейт над пустотой.
        _kw = dict(semantic=world.semantic, nav=float(world.nav_hint()), depth_law=world.depth_law(), skip_recall=True, dt=0.06, frame_right=world.render_right())
        _ok = set(__import__('inspect').signature(rt.feed_video_frame).parameters)
        tr = rt.feed_video_frame(world.render(), **{k: v for k, v in _kw.items() if k in _ok})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        _PAIRED = ("надвигание", "эгодвижение", "поток пола", "зум")
        seen = set()
        for k in _PAIRED:
            seen |= FRAMES.get(k, set())
        per_tick.append((sorted(set(WIDTHS)), len(seen), dict(FRAMES)))

    print(f"тиков: {len(per_tick)}\n")
    bad_w = [t for t in per_tick if len(t[0]) > 1]
    bad_f = [t for t in per_tick if t[1] > 1]        # у ЧЕТЫРЁХ парных текущий кадр ОДИН
    print(f"① ШИРИНА СЕТЧАТКИ: разных объявлений за тик — "
          f"{max(len(t[0]) for t in per_tick)} (макс), значения {sorted({w for t in per_tick for w in t[0]})}")
    print(f"② ТЕКУЩИЙ КАДР у четырёх парных органов: {max(t[1] for t in per_tick)} "
          f"тождеств за тик (обязано быть 1)")
    print(f"③ ЧИСТЫЕ ФУНКЦИИ: несовпадений при тождественных входах — {len(set(IMPURE))} "
          f"{sorted(set(IMPURE)) if IMPURE else ''}")

    print("\n" + "=" * 88)
    bad = bool(bad_w) or bool(bad_f) or bool(IMPURE)
    if bad_w:
        print(f"⊗ **FAIL ①** — за тик объявлено НЕСКОЛЬКО ширин сетчатки: {bad_w[0][0]}")
        print("  Всё пиксельное (ядро Gabor, окно приоритета, порог части, диапазон стерео)")
        print("  выводится из неё ⇒ органы одного тика откалиброваны по РАЗНОМУ углу, молча.")
    if bad_f:
        print(f"⊗ **FAIL ②** — за тик в ходу {bad_f[0][1]} разных кадров: у кого-то свой источник.")
    if IMPURE:
        print(f"⊗ **FAIL ③** — чистая функция на ТОЖДЕСТВЕННЫХ входах ответила разное: {sorted(set(IMPURE))}")
        print("  Значит у неё есть скрытое состояние либо недетерминизм внутри.")
    if not bad:
        print("⊙ РАСХОЖДЕНИЙ НЕТ: одна ширина на тик · один текущий кадр · чистые функции чисты.")
        print("  ⚠ Это отсутствие улик на ТРЁХ названных стыках, а не доказательство согласия везде.")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
