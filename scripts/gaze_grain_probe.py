"""gaze_grain_probe — читалка ГЛАЗА: есть ли периферия, как вещь ВХОДИТ, чем отбор органа отличается
от равномерного порога.

⊙⊙⊙ ИСТОРИЯ ЭТОГО ФАЙЛА — она и есть его главный урок. Проба заводилась, чтобы решить, строить ли
полукруг зрения (`R = угловой размер ÷ зерно(эксцентриситет)`, анизотропно, правит ОБНАРУЖЕНИЕМ), и
СНАЧАЛА ЗАКРЫЛА ЕГО: периферии нет — 41% кадра внутри фовеи, дальше двух её радиусов 11%, закон
двигает 3.6% силуэтов. Замер был верен. **Вывод был неверен**, потому что не был задан вопрос
«периферии нет у МИРА или у НАШЕГО ГЛАЗА?». У глаза: он ставил ТРИ фовеи за тик 180 мс там, где у
человека одна, а саккад 3-4 в СЕКУНДУ. Одна фовея — и периферия 11% → 44%, а закон из «двигает 3.6%»
стал «отсекает 22% находок».
⇒ **Отрицательный результат на сломанном органе — не отрицательный результат.** Подсказка-симптом:
закрытие опиралось на СВОЙСТВО НАШЕЙ КОНСТРУКЦИИ («фовея такая»), а не на свойство предмета.

Что читается сейчас:
  ① ГДЕ живёт найденное — эксцентриситет силуэта от ближайшей ФИКСАЦИИ, в радиусах фовеи (ИЗОТРОПНО, см. saccade.fovea_radius).
  ② РАЗМЕР ПРИ РОЖДЕНИИ — бинарен ли вход. (Пре-регистрация была резкой: если порог правит входом,
     размер при рождении обязан быть почти константой. НЕ сбылось — 18/25/44 px при пороге 14.9.
     Это по-прежнему верно; неверно было заключить отсюда, что закон не нужен.)
  ③ сколько держится вход · ④ чем отбор органа отличается от РАВНОМЕРНОГО порога (жив ли закон) ·
  ⑤ ⭐ ЕСТЬ ЛИ ПЕРИФЕРИЯ — по пикселям кадра. Это и есть тот раздел, что перевернул вердикт.

⚠ Гоняем через ПРОДАКШЕНОВСКИЙ тракт `feed_visual_field` (саккада → `see_place` → `see_object`), а не
через `see_object` напрямую, как это делают гейты карты: напрямую глаз НЕ ДВИГАЕТСЯ ВОВСЕ, а порог
обнаружения теперь локален ко взгляду ⇒ на прямом вызове закон молчит и судить его нечем.

⚠ Проба НЕ ФИЛЬТРУЕТ, а НАБЛЮДАЕТ: наружу отдаётся ровно то, что вернул орган; полный набор компонент
берётся отдельным вызовом только в лог. Радиус фовеи и число фиксаций читаются У ПРОДАКШЕНА, не
назначаются здесь — иначе проба меряет свою копию глаза.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_drive_route N_FRAMES=400 .venv/Scripts/python.exe scripts/gaze_grain_probe.py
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

MIN_FRAC = 0.006          # порог продакшена, читается из сигнатуры ниже — здесь только для печати
# ⊙⊙ N_FIX — СКОЛЬКО ФОВЕЙ У ГЛАЗА ЗА ОДИН ТИК. Продакшен ставит три (`feed_visual_field`
# n_fixations=3), у человека фовеа ОДНА, а саккад ~3-4 в СЕКУНДУ, то есть меньше одной за тик
# 180 мс. Три острова высокой остроты в один миг — не глаз, а три глаза. Ручка здесь, чтобы
# «есть ли периферия» можно было спросить КОНТРФАКТИЧЕСКИ, а не рассуждением.
# ⚠ По умолчанию проба НЕ НАЗНАЧАЕТ это число, а читает его у продакшена (`feed_visual_field`) —
# иначе она мерила бы свою копию глаза и не заметила бы, если продакшен разойдётся с ней.
N_FIX = os.environ.get("N_FIX")


def main():
    from api.runtime import Runtime
    import process.video as _pv
    import inspect

    from utils.recording import open_set
    rec = open_set(n=int(os.environ.get("N_FRAMES", 400)))
    if rec is None or not rec.has_depth:
        print(f"  [SKIP] нужны frames/depths в {DATA}")
        return 1
    n = rec.n
    prod_frac = float(inspect.signature(_pv._depth_segments).parameters["min_frac"].default)
    print(f"кадров {n} · порог продакшена {prod_frac:.4f} площади кадра\n")

    rt = Runtime(auto_load=False)
    _orig = _pv._segment_objects
    log: list = []            # (кадр, площадь_дроб, cx, cy, прошёл_ли_порог)

    def _seg(img, depth=None, *a, **k):
        # ⚠⚠ ПРОБА НЕ ФИЛЬТРУЕТ — она НАБЛЮДАЕТ. Первая версия отбирала маски сама (равномерным
        # порогом) и отдавала свой список наружу: пока порог и был равномерным, это совпадало с
        # продакшеном, а как только обнаружение стало локальным ко взгляду — проба МОЛЧА ОТКЛЮЧАЛА
        # закон, продолжая называться его измерителем. Теперь наружу идёт ровно то, что вернул орган,
        # а полный набор компонент (пол = его собственные 4 px) берётся ОТДЕЛЬНО, только в лог.
        out = _orig(img, depth, *a, **k)
        if depth is None:
            return out
        d = np.asarray(depth, dtype=float)
        def _key(mm):
            a = np.asarray(mm)
            ys, xs = np.where(a)
            return int(a.sum()), int(xs.mean()), int(ys.mean())
        taken = {_key(m) for m in (out or [])}
        for m in _pv._depth_segments(d, min_frac=0.0):
            s, cx, cy = _key(m)
            log.append((len(seen_frames), s / float(d.size), cx / d.shape[1],
                        cy / d.shape[0], (s, cx, cy) in taken))
        return out
    _pv._segment_objects = _seg

    seen_frames: list = []      # длина = номер текущего кадра для лога выше
    fix_log: list = []          # кадр → [(x,y) фиксаций, нормированные]
    try:
        for i in range(n):
            if N_FIX is None:
                rt.feed_visual_field(rec.frame(i), **{k: v for k, v in rec.feed_kwargs(i).items() if k in ('depth', 'frame_right')})
            else:
                rt.feed_visual_field(rec.frame(i), n_fixations=int(N_FIX), **{k: v for k, v in rec.feed_kwargs(i).items() if k in ('depth', 'frame_right')})
            fix_log.append([tuple(p) for p, _c in (getattr(rt, "_last_fixations", None) or [])])
            seen_frames.append(i)
    finally:
        _pv._segment_objects = _orig

    if not log:
        print("  [SKIP] сегментатор не отдал ни одного силуэта")
        return 1
    L = np.asarray([(f, a, cx, cy, float(k)) for f, a, cx, cy, k in log], dtype=float)
    fi, area, cx, cy, kept = L[:, 0].astype(int), L[:, 1], L[:, 2], L[:, 3], L[:, 4] > 0.5
    H, W = rec.frames.shape[1], rec.frames.shape[2]
    # ⚠ Радиус берём У ПРОДАКШЕНА (`saccade.fovea_radius`), а не своей константой — иначе проба
    # мерила бы другую величину, чем та, которой живёт орган.
    from process.saccade import fovea_radius
    r_fov = fovea_radius((H, W))

    # эксцентриситет от БЛИЖАЙШЕЙ фиксации этого кадра, в радиусах фовеи
    ecc = np.full(len(L), np.nan)
    for j in range(len(L)):
        fx = fix_log[fi[j]] if fi[j] < len(fix_log) else []
        if not fx:
            continue
        px, py = cx[j] * W, cy[j] * H
        # ⚠ фиксации приходят НОРМИРОВАННЫМИ (`_last_fixations` делит на ширину/высоту) —
        # смешать их с пикселями значит померить чужую величину и не заметить этого
        ecc[j] = min(float(np.hypot(px - x * W, py - y * H)) for x, y in fx) / r_fov
    have = ~np.isnan(ecc)

    print("① ГДЕ ЖИВЁТ НАЙДЕННОЕ (эксцентриситет от ближайшей фиксации, в радиусах фовеи)")
    print(f"   фиксаций на кадр: медиана {np.median([len(f) for f in fix_log]):.0f}"
          f" · кадров без единой фиксации {sum(1 for f in fix_log if not f)}")
    if have.sum() < 20:
        print("   [SKIP] глаз не двигался — эксцентриситет мерить не от чего")
        return 1
    k = kept & have
    print(f"{'':<26}{'медиана e':>11}{'доля e>1':>10}{'доля e>2':>10}{'n':>8}")
    for nm, sel in (("прошедшие порог", k), ("ПОДпороговые", (~kept) & have)):
        if sel.sum() >= 10:
            print(f"{nm:<26}{np.median(ecc[sel]):>11.2f}{(ecc[sel] > 1).mean():>10.0%}"
                  f"{(ecc[sel] > 2).mean():>10.0%}{int(sel.sum()):>8}")
    print(f"   → {(ecc[k] > 1).mean():.0%} того, что орган находит, лежит ВНЕ фовеи —"
          f" {'порог работает в основном на периферии' if (ecc[k] > 1).mean() > 0.5 else 'находки жмутся ко взгляду'}")

    # ── ② размер при рождении: бинарен ли вход ────────────────────────────────────────────────
    # силуэт «родился», если в прошлом кадре рядом (в пределах своего радиуса) не было силуэта
    # сопоставимого размера. Трек по перекрытию строить нельзя — шаг записи ~1 м, кадры далеки.
    born = np.zeros(len(L), bool)
    by_frame: dict = {}
    for j in range(len(L)):
        by_frame.setdefault(fi[j], []).append(j)
    for j in range(len(L)):
        if not kept[j]:
            continue
        prev = by_frame.get(fi[j] - 1, [])
        rad = np.sqrt(area[j] * H * W / np.pi)
        px, py = cx[j] * W, cy[j] * H
        near = [p for p in prev if kept[p]
                and np.hypot(cx[p] * W - px, cy[p] * H - py) < max(rad, 6.0) * 2.0
                and 0.5 <= (area[p] / max(area[j], 1e-9)) <= 2.0]
        born[j] = not near
    side = np.sqrt(area * H * W)                     # сторона силуэта в пикселях
    bar = np.sqrt(prod_frac * H * W)
    b = born & kept
    print("\n② ⭐ РАЗМЕР ПРИ РОЖДЕНИИ — бинарен ли вход")
    print(f"   порог продакшена = {bar:.1f} px стороны ({prod_frac:.4f} площади)")
    if b.sum() >= 20:
        q = np.percentile(side[b], [25, 50, 75, 90])
        print(f"   родившихся: {int(b.sum())} · сторона px: квартили"
              f" {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} · 90-й {q[3]:.1f}")
        tight = float((side[b] < 1.3 * bar).mean())
        print(f"   доля рождённых В ПРЕДЕЛАХ 1.3× порога: {tight:.0%}")
        print(f"   → {'ВХОД БИНАРЕН — вещь рождается, ПЕРЕСЕКАЯ порог, а не подрастая' if tight > 0.5 else 'вход и без закона ПОСТЕПЕНЕН — вещи рождаются на разных размерах'}")
    else:
        print("   [SKIP] мало рождений")

    # ── ③ пробег ──────────────────────────────────────────────────────────────────────────────
    runs: dict = {}
    for j in range(len(L)):
        if kept[j]:
            runs.setdefault(fi[j], 0)
            runs[fi[j]] += 1
    live = np.asarray([runs.get(i, 0) for i in range(n)], dtype=float)
    print("\n③ СКОЛЬКО ДЕРЖИТСЯ ВХОД")
    print(f"   силуэтов на кадр: медиана {np.median(live):.0f} · кадров без единого"
          f" {int((live == 0).sum())} ({(live == 0).mean():.0%})")
    if b.sum() >= 20 and kept.sum() >= 20:
        print(f"   доля РОЖДЁННЫХ среди всех прошедших порог: {b.sum() / kept.sum():.0%}"
              f" — {'вход ПЕРЕСОБИРАЕТСЯ каждый кадр' if b.sum() / kept.sum() > 0.5 else 'вход переживает кадр'}")

    # ── ④ что изменил бы закон ────────────────────────────────────────────────────────────────
    # зерно(e) = зерно₀·(1 + e)², где e в радиусах фовеи и зерно(1 радиус) = нынешний порог
    # ⇒ зерно₀ = порог/4, и закон НЕ ВВОДИТ НИ ОДНОЙ НОВОЙ КОНСТАНТЫ: он расселяет ту, что есть.
    # ④ читает то, что орган СДЕЛАЛ, против равномерного правила — так вопрос стоит одинаково,
    # включён закон или нет: «чем отбор органа отличается от единого порога по кадру».
    uni = have & (area >= prod_frac)
    print("\n④ ЧЕМ ОТБОР ОРГАНА ОТЛИЧАЕТСЯ ОТ РАВНОМЕРНОГО ПОРОГА  (закон: зерно(e) = порог·((1+e)/2)²)")
    print(f"   орган ВПУСТИЛ то, что равномерный отверг: {int((kept & ~uni & have).sum())}")
    print(f"   орган ОТСЁК то, что равномерный впустил:  {int((~kept & uni).sum())}")
    print(f"   силуэтов на кадр: орган {k.sum() / max(1, n):.1f} · равномерный {uni.sum() / max(1, n):.1f}")
    if (kept & ~uni & have).sum() >= 10:
        _s = kept & ~uni & have
        print(f"   впущенные: медиана e {np.median(ecc[_s]):.2f} · сторона {np.median(side[_s]):.1f} px")
    if (~kept & uni).sum() >= 10:
        _s = ~kept & uni
        print(f"   отсечённые: медиана e {np.median(ecc[_s]):.2f} · сторона {np.median(side[_s]):.1f} px")
    print(f"   → {'ЗАКОН ЖИВОЙ — отбор органа локален ко взгляду' if int((~kept & uni).sum()) + int((kept & ~uni & have).sum()) > 20 else 'отбор совпадает с равномерным — закон НЕ действует (взгляда нет?)'}")
    # ── ⑤ есть ли вообще ПЕРИФЕРИЯ, на которой градиенту остроты работать ────────────────────
    # ⊙⊙ Несущий вопрос, а не украшение: закон об эксцентриситете не может ничего изменить там,
    # где эксцентриситета нет. Фовеа объявлена радиусом 0.30·min(H,W), а глаз ставит по три
    # фиксации за кадр — если их острова покрывают кадр, «периферии» не существует, и дело не
    # в законе. Считаю по ПИКСЕЛЯМ кадра, а не по силуэтам: силуэты — уже отобранная выборка.
    yy, xx = np.mgrid[0:H, 0:W]
    cov = []
    for fx in fix_log:
        if not fx:
            continue
        e = np.full((H, W), np.inf)
        for x, y in fx:
            e = np.minimum(e, np.hypot(xx - x * W, yy - y * H) / r_fov)
        cov.append((float((e <= 1).mean()), float((e > 2).mean()), float(np.median(e))))
    if cov:
        c = np.asarray(cov, dtype=float)
        print("\n⑤ ⭐ ЕСТЬ ЛИ ПЕРИФЕРИЯ (по пикселям кадра, эксцентриситет до ближайшей фиксации)")
        print(f"   радиус фовеи {r_fov:.0f} px на кадре {W}×{H} · фиксаций за кадр"
              f" {np.median([len(f) for f in fix_log]):.0f}")
        print(f"   доля кадра ВНУТРИ фовеи: {np.median(c[:, 0]):.0%} ·"
              f" дальше двух радиусов: {np.median(c[:, 1]):.0%} ·"
              f" медианный эксцентриситет {np.median(c[:, 2]):.2f}")
        print(f"   → {'ПЕРИФЕРИИ НЕТ — острова взгляда накрывают кадр, градиенту остроты негде работать' if np.median(c[:, 1]) < 0.15 else 'периферия есть — закону есть на чём действовать'}")

    print("\n⚠ КОНТРОЛЬ, без которого «стало лучше» = «масок больше»: равномерный порог, подобранный")
    print("   на ТО ЖЕ среднее число масок. Он ставится в самой стройке, здесь только счёт.")
    _tgt = k.sum() / max(1, n)                   # объём ОРГАНА — с ним и надо равнять контроль
    if have.sum() > 20 and _tgt > 0:
        lo, hi = 1e-6, 0.2
        for _ in range(40):                      # порог, дающий столько же масок при равномерном правиле
            mid = 0.5 * (lo + hi)
            if (area[have] >= mid).sum() / max(1, n) > _tgt:
                lo = mid
            else:
                hi = mid
        print(f"   равномерный порог того же объёма: {0.5 * (lo + hi):.5f} площади"
              f" ({np.sqrt(0.5 * (lo + hi) * H * W):.1f} px стороны)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
