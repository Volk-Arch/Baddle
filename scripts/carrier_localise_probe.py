"""carrier_localise_probe — носитель БЕЗ мест: профиль → гиппокамп → «где я» в метрах.

Найдено 07-29 (`temporal_context_probe`): профиль удержания «что ⊕ как давно» различает место 0.353,
дрейфует плавно (0.406 → 0.048 на 0-3 … 80+ м), а именованный чанк-код места различает **0.000** — одна
физическая точка на другом круге получает другое имя чаще чем в половине случаев. Рамка Игоря: «нет
никаких А-Б, есть только объекты, а остальное различается ВРЕМЕНЕМ» · «чанкование — деление непрерывного».

Полумеры через чанковый слой деградируют — мерено: подать в суперпозицию веса удержания (то есть время)
ухудшает запас 1.19× → 1.10×, потому что взвешенное сравнивается с чанками из невзвешенного. Значит
проверять надо носитель ЦЕЛИКОМ, без имён.

Конструкция без нарезки: профиль каждого кадра кладётся в ГИППОКАМП (`PhaseMemory.add` сливает похожие
на лету по порогу — накопление по сходству, а не резка), «где я» = `retrieve` ближайшего снимка.
Границы нет нигде.

⚠ ГЕЙТ ЧЕСТНЕЕ НЫНЕШНЕГО: не «повторяется ли порядок имён», а ОШИБКА ЛОКАЛИЗАЦИИ В МЕТРАХ на последнем
круге — учим на ранних кругах, спрашиваем на последнем, эталон = позы (они судят ЗАПИСЬ). Та же мерка,
которой `see_place` отчитывается о медиане 1.2 м. Контроль — СЛУЧАЙНЫЙ снимок из памяти.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/carrier_localise_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from utils.determinism import pin  # noqa: E402

pin()

# ⊙ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: с 08-13 «что тут пол» спрашивает `figure`, а ожидаемый ход есть
# ГЕОМЕТРИЯ КАМЕРЫ. Без него у органа нет вопроса и он молчит — на этом сутки стоял мёртвым
# объектный этаж. Записи `media/` сняты CARLA: 90°, камера ровная.
from process.carla_host import EYE_H_M as _EYE_H_M, v_design_h as _vdh  # noqa: E402
_LAW = {"fov_deg": 90.0, "v_design": _vdh(_EYE_H_M), "eye_h": float(_EYE_H_M),
        "horizon_frac": 0.5, "heading_frac": 0.5}


def main():
    from api.runtime import Runtime
    from core.phase_memory import PhaseMemory

    from utils.recording import open_set
    rec = open_set()
    if rec is None or not rec.has_depth or rec.poses is None:
        print(f"  [SKIP] нужны frames/depths/poses в {DATA}")
        return 1
    n, lap, xy = rec.n, rec.lap, rec.xy
    laps = sorted(set(lap.tolist()))
    last = laps[-1]
    print(f"кадров {n} · кругов {len(laps)} · учим на {laps[:-1]}, спрашиваем на {last}\n")

    # ⚠⚠ ЧИТАЕМ ПРОДАКШЕН, А НЕ СВОЮ КОПИЮ. Первая версия строила PhaseMemory сама и мерила СВОЙ
    # вариант органа — молчаливый стык, на котором этот проект уже горел. Теперь носитель живёт в
    # `see_object` (`_place_trace` ⊕ `_place_here`), и проба лишь сопоставляет его ответ с позами.
    rt = Runtime(auto_load=False)
    step_frame: dict = {}         # шаг носителя → кадр, на котором он лёг
    asked = err = 0
    errs, ctl, fore, tail, agree = [], [], [], [], []
    # ⊙⊙ МЕДЛЕННЫЙ СЛЕД — тот же приём, другая постоянная (0.95 против 0.85 у окна). Мерено ранее:
    # крутизна у постоянных РАЗНЕСЕНА по дальностям, и на 40-80 м медленная даёт спад 0.073 против
    # 0.031 у оконной — то есть именно там, где живут двойники. ⚠ Склейка масштабов уже мерена и НЕ
    # работает (усреднение гасит); здесь другое применение — спросить медленный ТАМ, ГДЕ БЫСТРЫЙ СПУТАЛ.
    slow: dict = {}
    slow_hist: dict = {}      # шаг → снимок медленного следа
    slow_q: list = []
    rng = np.random.default_rng(0)
    for i in range(n):
        # ⚠ СЦЕНУ ТОЖЕ КОРМИМ: носитель спрашивает и геометрию (`_scene_focus`), а прежняя версия
        # пробы звала только `see_object` — то есть мерила бы орган с отключённым третьим голосом.
        # ⚠⚠ ГЛУБИНА ИДЁТ КАНАЛОМ СУБСТРАТА, а не метрами капчура: на метрах `ground_domain` не
        # находит пола вовсе (горизонт падает в аварийный откат на половину высоты), небо
        # становится ближайшей поверхностью и слипается в маску на четверть кадра. Мерено —
        # `utils/recording.py`. Прежняя версия этой пробы кормила орган ВЫВЕРНУТЫМ.
        _fr = rec.frame(i)
        rt.see_place(_fr)
        rt.see_object(_fr, **{k: v for k, v in rec.feed_kwargs(i).items()
                                      if k in ('depth', 'frame_right')})
        st = int(getattr(rt, "_place_step", 0))
        here = getattr(rt, "_place_here", None)
        if st and st not in step_frame:
            step_frame[st] = i
            _p = getattr(rt, "_place_by_things", None)
            seen_now = {k for k, w in (getattr(_p, "_hold", None) or {}).items()
                        if w > 0.9 and not str(k).startswith("chunk:")}   # то, что ТОЛЬКО что видели
            for k in list(slow):
                slow[k] *= 0.95
                if slow[k] < 1e-3:
                    del slow[k]
            for k in seen_now:
                slow[k] = slow.get(k, 0.0) + 1.0
            slow_hist[st] = dict(slow)
        if lap[i] != last or here is None:
            continue
        asked += 1
        f = step_frame.get(int(round(here[0])))
        if f is None:
            err += 1
            continue
        errs.append(float(np.hypot(*(xy[f] - xy[i]))))
        ks = [xy[v] for v in step_frame.values()]
        ctl.append(float(np.hypot(*(ks[int(rng.integers(len(ks)))] - xy[i]))))
        # ⊙⊙⊙ ЧТО ЗА ПРОМАХИ В ХВОСТЕ — две болезни, лечатся ПРОТИВОПОЛОЖНО:
        #   · ДВОЙНИКИ (одна компания вещей в разных концах маршрута) ⇒ промах с ВЫСОКИМ сходством,
        #     «уверенно неверно» — чинить различимость;
        #   · ГОЛОДНЫЙ УЧАСТОК (вещей мало, профиль вырожден) ⇒ промах с НИЗКИМ сходством и малым
        #     окном — чинить вход.
        _pbt = getattr(rt, "_place_by_things", None)
        _held = len([k for k in (getattr(_pbt, "_hold", None) or {})
                     if not str(k).startswith("chunk:")]) if _pbt else 0
        tail.append((errs[-1], float(here[1]), _held))
        # ⊙⊙⊙ СОГЛАСИЕ ДВУХ КОДОВ КАК УВЕРЕННОСТЬ: геометрия сцены и временнóй контекст вещей
        # построены из РАЗНОГО и указывают каждый на свой момент прошлого. Если на один и тот же —
        # субстрат здесь уверен. Вопрос пробы: предсказывает ли расхождение ОШИБКУ?
        _ag = getattr(rt, "_place_agree", None)
        if _ag is not None:
            agree.append((errs[-1], float(_ag)))
        # ⊙ …и МЕДЛЕННЫЙ след для тех же вопросов: двойники делят текущее окно, но отличаются
        # ПРЕДЫДУЩИМ. Разводит ли он то, что быстрый спутал, — вопрос к этим же кадрам.
        slow_q.append((st, dict(slow), f, i))
        # ⊙⊙⊙ …И ПРЕДСКАЗАНИЕ: «что дальше» = следующий снимок вдоль следа. Записываем (шаг сейчас,
        # шаг вспомненного, шаг его преемника) и разбираем ПОСЛЕ прогона — будущего в момент вопроса
        # ещё нет, и подглядывать в него нельзя.
        nxt = getattr(rt, "_place_next", None)
        if nxt is not None:
            fore.append((st, float(nxt[1]), float(nxt[0])))

    _tr = getattr(rt, "_place_trace", None)
    print(f"снимков в следе: {len(getattr(_tr, '_snapshots', []) or [])} за {n} кадров"
          f" · шагов носителя {int(getattr(rt, '_place_step', 0))}")
    print(f"спрошено на последнем круге: {asked} · не разобрано: {err}")
    if len(errs) < 20:
        print("  [SKIP] мало ответов — конструкция не отвечает")
        return 1
    e, c = np.asarray(errs), np.asarray(ctl)
    print(f"\n{'':<22}{'медиана':>10}{'90-й':>10}{'<10 м':>9}")
    print(f"{'ОШИБКА «где я»':<22}{np.median(e):>10.1f}{np.percentile(e, 90):>10.1f}{(e < 10).mean():>9.0%}")
    print(f"{'случайный снимок':<22}{np.median(c):>10.1f}{np.percentile(c, 90):>10.1f}{(c < 10).mean():>9.0%}")
    print(f"\n→ {'НОСИТЕЛЬ ЛОКАЛИЗУЕТ' if np.median(e) < 0.3 * np.median(c) else 'носитель НЕ локализует — не отличается от случайного снимка'}"
          f"  ({np.median(e):.1f} м против {np.median(c):.1f} м)")
    print("⊙ Без имён, без границ, без графа: память сливает похожее сама, «где я» = ближайший снимок.")

    # ── ПРЕДСКАЗАНИЕ: сбылось ли «что дальше» ────────────────────────────────────────────────
    # Предсказан снимок-преемник вспомненного, а шаг вперёд = разрыв между ними. Значит проверять
    # надо ПОЗУ, в которой субстрат окажется через СТОЛЬКО ЖЕ шагов, против позы предсказанного
    # снимка. ⚠ Два контроля, и оба нужны: СЛУЧАЙНЫЙ снимок (несёт ли предсказание хоть что-то) и
    # «ОСТАТЬСЯ НА МЕСТЕ» (не выигрывает ли оно просто потому, что за 10 шагов уезжаешь недалеко —
    # предсказание, которое не может провалиться, у нас в чек-листе с самого начала).
    if len(tail) >= 40:
        t = np.asarray(tail, dtype=float)          # [ошибка, сходство, вещей в окне]
        ok, bad = t[t[:, 0] < 10.0], t[t[:, 0] >= 10.0]
        print(f"\n⊙ ХВОСТ: {len(bad)} промахов ≥10 м из {len(t)} ({len(bad) / len(t):.0%})")
        print(f"{'':<18}{'сходство':>10}{'вещей в окне':>14}")
        for nm, g in (("попал  (<10 м)", ok), ("ПРОМАХ (≥10 м)", bad)):
            if len(g):
                print(f"{nm:<18}{np.median(g[:, 1]):>10.3f}{np.median(g[:, 2]):>14.1f}")
        if len(bad) >= 10 and len(ok) >= 10:
            hi = np.median(bad[:, 1]) >= 0.9 * np.median(ok[:, 1])
            thin = np.median(bad[:, 2]) < 0.75 * np.median(ok[:, 2])
            print(f"   → {'ДВОЙНИКИ — промах идёт с тем же сходством, что попадание: уверенно неверно' if hi and not thin else ('ГОЛОДНЫЙ УЧАСТОК — в промахах окно беднее' if thin else 'ни то ни другое — смотреть дальше')}")

        # …РАЗВЁЛ БЫ ЛИ МЕДЛЕННЫЙ СЛЕД то, что быстрый спутал: у промаха берём ВЕРНЫЙ снимок (ближайший
        # по позе среди старших) и НЕВЕРНЫЙ (тот, что вернул носитель) и спрашиваем, кого медленный
        # ставит выше. ⚠ Это не «сделает ли лучше», а «есть ли ТАМ информация» — построения ещё нет.
    if slow_q and tail:
        def _c(a, b):
            if not a or not b:
                return -1.0
            na = np.sqrt(sum(v * v for v in a.values())) or 1.0
            nb = np.sqrt(sum(v * v for v in b.values())) or 1.0
            return float(sum(v * b[k] for k, v in a.items() if k in b) / (na * nb))
        fixed = total = 0
        for (st, sp, f_wrong, i), (e, _s, _h) in zip(slow_q, tail):
            if e < 10.0:
                continue
            older = [s for s in slow_hist if s <= st - 10]
            if len(older) < 5:
                continue
            true_s = min(older, key=lambda s: float(np.hypot(*(xy[step_frame[s]] - xy[i]))))
            if float(np.hypot(*(xy[step_frame[true_s]] - xy[i]))) > 10.0:
                continue                      # верного соседа в памяти нет — не в чем винить читателя
            wrong_s = next((s for s in older if step_frame.get(s) == f_wrong), None)
            if wrong_s is None:
                continue
            total += 1
            fixed += int(_c(sp, slow_hist[true_s]) > _c(sp, slow_hist[wrong_s]))
        if total >= 10:
            print(f"\n⊙ РАЗВЁЛ БЫ МЕДЛЕННЫЙ СЛЕД: {fixed} из {total} промахов ({fixed / total:.0%})")
            print(f"   → {'ДА — информация о том, КАК СЮДА ПОПАЛ, различает двойников' if fixed / total > 0.6 else 'НЕТ — медленный след двойников не разводит, дело не в горизонте памяти'}")


    if len(agree) >= 40:
        a = np.asarray(agree, dtype=float)      # [ошибка, расхождение в шагах]
        q = np.percentile(a[:, 1], [33, 66])
        print("\n⊙ СОГЛАСИЕ ДВУХ КОДОВ — работает ли оно как УВЕРЕННОСТЬ")
        print(f"{'расхождение':<22}{'ошибка, м':>11}{'<10 м':>8}{'n':>7}")
        rows = []
        for nm, sel in (("совпали (низ трети)", a[:, 1] <= q[0]),
                        ("середина", (a[:, 1] > q[0]) & (a[:, 1] <= q[1])),
                        ("разошлись (верх)", a[:, 1] > q[1])):
            g = a[sel]
            if len(g) >= 10:
                rows.append((nm, float(np.median(g[:, 0])), float((g[:, 0] < 10).mean()), len(g)))
                print(f"{nm:<22}{rows[-1][1]:>11.1f}{rows[-1][2]:>8.0%}{len(g):>7}")
        if len(rows) >= 2:
            lo, hi = rows[0], rows[-1]
            # ⚠⚠ ВЫРОЖДЕННАЯ ВЫБОРКА НЕ ВЫНОСИТ ПРИГОВОРА. На ЗНАКОМОЙ записи носитель не ошибается
            # вовсе — 0.4 м и 100% <10 м во всех трёх третях, — и расхождению нечего предсказывать.
            # Прежняя строка печатала здесь «как уверенность не годится», то есть отдавала ОТСУТСТВИЕ
            # РАЗБРОСА за отрицательный результат; это ровно та яма, что записана в докам («нет
            # распределения → отдаётся как экстремум»). Судить величину может только запись, где
            # субстрат ДОЛЖЕН потеряться, и она есть: `kidnap_probe` даёт 4 шага дома против 354.5
            # похищенным (88×) там, где сходство вспомненного не падает вовсе. Бар взят не с потолка —
            # это тот же «<10 м», которым отчитывается вся проба.
            if float(np.percentile(a[:, 0], 90)) < 10.0:
                print(f"   → ВЫБОРКА НЕ СУДИТ — носитель здесь не ошибается (90-й перцентиль"
                      f" {float(np.percentile(a[:, 0], 90)):.1f} м), расхождению нечего предсказывать."
                      f" Гейт величины — `kidnap_probe`, на записи с ПОТЕРЕЙ")
            else:
                print(f"   → {'СОГЛАСИЕ ПРЕДСКАЗЫВАЕТ ТОЧНОСТЬ — это искомая «насколько я знаю»' if hi[1] > 2 * lo[1] or lo[2] - hi[2] > 0.15 else 'расхождение НЕ связано с ошибкой — как уверенность не годится'}"
                      f"  ({lo[1]:.1f} м при согласии против {hi[1]:.1f} м при расхождении)")

    # ⚠⚠ ОДНО ЧИСЛО ЗДЕСЬ ВРЁТ. Соседние снимки отстоят на ~2.6 шага (525 снимков на 1355), то есть
    # «следующий» — это два с половиной метра вперёд, где «буду примерно там же» верно почти всегда:
    # предсказание, которое НЕ МОЖЕТ ПРОВАЛИТЬСЯ. Поэтому меряется КРИВАЯ ПО ГОРИЗОНТУ (k снимков
    # вперёд), и на каждом горизонте рядом стоят оба контроля. Вопрос не «сбывается ли», а «где оно
    # перестаёт быть тривиальным и продолжает ли сбываться ТАМ».
    # ⊙⊙⊙ И ГЛАВНАЯ ПОПРАВКА (Игорь 07-29): «40 шагов — это даже не зона предсказания, это ВИДИМАЯ
    # ОБЛАСТЬ». Он прав, и прежний список горизонтов не мог этого вскрыть: 40 шагов ≈ 36 м, а
    # `carla_host.VIEW_M` = 60 м есть предел, за которым близость обнуляется — то есть субстрат
    # физически не видит дальше. Всё, что мерено внутри 60 м, могло быть не памятью, а зрением.
    # Поэтому горизонты продлены ЗА предел видимости, и рядом печатается пройденный путь В МЕТРАХ:
    # вопрос не «сбывается ли», а «переживает ли предсказание границу видимого».
    from process.carla_host import VIEW_M
    ts_sorted = sorted(step_frame)
    print(f"\n{'горизонт':<10}{'путь, м':>9}{'предсказано':>12}{'стоять':>9}{'случайно':>10}"
          f"{'<10 м пред':>12}{'<10 м стоять':>14}   n")
    won = []
    for k in (1, 2, 5, 10, 20, 40, 80, 160, 320):
        pe, ps, pr, walked = [], [], [], []
        for st, hts, nts in fore:
            # k-й снимок вперёд от ВСПОМНЕННОГО, и на столько же шагов вперёд смотрим в реальности
            fwd = [t for t in ts_sorted if t > hts][:k]
            if len(fwd) < k:
                continue
            nts_k, gap = fwd[-1], int(round(fwd[-1] - hts))
            f_pred, f_true = step_frame.get(int(round(nts_k))), step_frame.get(st + gap)
            if f_pred is None or f_true is None or gap <= 0:
                continue
            pe.append(float(np.hypot(*(xy[f_pred] - xy[f_true]))))
            ps.append(float(np.hypot(*(xy[step_frame[st]] - xy[f_true]))))
            ks = [xy[v] for v in step_frame.values()]
            pr.append(float(np.hypot(*(ks[int(rng.integers(len(ks)))] - xy[f_true]))))
            walked.append(float(np.hypot(*(xy[f_true] - xy[step_frame[st]]))))
        if len(pe) < 20:
            continue
        a, b, c2 = np.asarray(pe), np.asarray(ps), np.asarray(pr)
        _m = float(np.median(walked))
        print(f"{k:<10}{_m:>9.0f}{np.median(a):>12.1f}{np.median(b):>9.1f}{np.median(c2):>10.1f}"
              f"{(a < 10).mean():>12.0%}{(b < 10).mean():>14.0%}   {len(a)}"
              f"{'   ← за пределом видимости' if _m > VIEW_M else ''}")
        # ⊙ Побеждает только тот горизонт, где предсказание бьёт СЛУЧАЙНОЕ вдвое И обходит
        # НЕПОДВИЖНОСТЬ по доле попаданий, а не только по медиане (медиана прощает длинный хвост).
        if np.median(a) < 0.5 * np.median(c2) and (a < 10).mean() > (b < 10).mean():
            won.append(k)
    print(f"\n→ {'ПРЕДСКАЗАНИЕ СБЫВАЕТСЯ на горизонтах ' + str(won) if won else 'предсказание НИ НА ОДНОМ горизонте не обходит неподвижность — носитель локализует, но не предвидит'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
