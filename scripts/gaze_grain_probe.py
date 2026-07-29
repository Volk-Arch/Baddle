"""gaze_grain_probe — ВХОД БИНАРЕН: порог обнаружения един по кадру и не знает, куда смотрит глаз.

В глазу сегодня два числа, говорящие об одном и том же, и оба — константы:
  · фовеа это ЖЁСТКИЙ КРУГ (`_select_gaze`: `rad = 0.30·min(H,W)`) — внутри всё, снаружи ничего;
  · обнаружение это ЕДИНЫЙ порог по всему кадру (`_depth_segments(min_frac=0.006)`).
У сетчатки так не бывает: разрешающая способность падает с эксцентриситетом непрерывно, поэтому вещь
не «включается», а ВХОДИТ — сперва как пятно на краю, потом, когда взгляд к ней подходит или она
подрастает, как силуэт с гранями. Модель (замерена 07-29): R = угловой размер ÷ зерно(эксцентриситет).

⊙ Проба НИЧЕГО НЕ СТРОИТ — она проверяет, есть ли что строить, и печатает то, что похоронило бы затею:

  ① ГДЕ живёт найденное — эксцентриситет силуэта от ближайшей ФИКСАЦИИ, в радиусах фовеи.
  ② ⭐ РАЗМЕР ПРИ РОЖДЕНИИ — √площади силуэтов, появившихся впервые. **Пре-регистрация: если вход
     бинарен, это распределение обязано быть УЗКИМ и сидеть на пороге** (вещь рождается, пересекая
     его, а не подрастая). Широкое распределение = вход и так постепенный, и полукруг не нужен.
  ③ ПРОБЕГ — сколько кадров подряд живёт силуэт. Короткий пробег у далёкого = вещь мигает на пороге.
  ④ ЧТО ИЗМЕНИЛ БЫ ЗАКОН — сколько подпороговых силуэтов лежит У ВЗГЛЯДА (закон их впустит) и сколько
     нынешних лежит ДАЛЕКО от него (закон их отсечёт). Без этого «надо строить» — вопрос вкуса.

⚠ Гоняем через ПРОДАКШЕНОВСКИЙ тракт `feed_visual_field` (саккада → `see_place` → `see_object`), а не
через `see_object` напрямую, как это делают гейты карты: напрямую глаз НЕ ДВИГАЕТСЯ ВОВСЕ, и
эксцентриситет мерить не от чего. Сегодня это не влияет ни на что (порог всё равно единый), но судить
полукруг на неподвижном глазу нельзя — это был бы тракт, питающийся нулём.

⚠ Сегментатор не переписываю: беру ЕГО ЖЕ `_depth_segments` с полом в 4 пикселя, чтобы увидеть и
подпороговое, а наружу отдаю ровно тот список, который отдал бы продакшен. Иначе проба меряла бы
свою копию органа.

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
FOVEA_FRAC = 0.30         # радиус фовеи в долях min(H,W) — `_select_gaze`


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
        if depth is None:
            return _orig(img, depth, *a, **k)
        d = np.asarray(depth, dtype=float)
        allm = _pv._depth_segments(d, min_frac=0.0)      # тот же орган, пол = его собственные 4 px
        keep = int(prod_frac * d.size)
        out = []
        for m in allm:
            s = int(np.asarray(m).sum())
            ys, xs = np.where(m)
            log.append((len(seen_frames), s / float(d.size), float(xs.mean()) / d.shape[1],
                        float(ys.mean()) / d.shape[0], s >= keep))
            if s >= keep:
                out.append(m)
        return out
    _pv._segment_objects = _seg

    seen_frames: list = []      # длина = номер текущего кадра для лога выше
    fix_log: list = []          # кадр → [(x,y) фиксаций, нормированные]
    try:
        for i in range(n):
            rt.feed_visual_field(rec.frame(i), n_fixations=3, depth=rec.depth(i))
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
    r_fov = FOVEA_FRAC * min(H, W)                       # радиус фовеи в пикселях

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
        print(f"   → {'ВХОД БИНАРЕН — вещь рождается, ПЕРЕСЕКАЯ порог, а не подрастая' if tight > 0.5 else 'вход и так постепенный — вещи рождаются на разных размерах, полукругу нечего чинить'}")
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
    law = prod_frac * ((1.0 + ecc) / 2.0) ** 2
    adm = have & (area >= law)
    print("\n④ ЧТО ИЗМЕНИЛ БЫ ЗАКОН  зерно(e) = порог·((1+e)/2)²  (у взгляда вчетверо мельче)")
    print(f"   впустил бы ПОДпороговых у взгляда: {int((adm & ~kept).sum())}"
          f" (из {int(((~kept) & have).sum())} подпороговых)")
    print(f"   отсёк бы нынешних на периферии:    {int((~adm & kept).sum())}"
          f" (из {int(k.sum())} прошедших)")
    print(f"   силуэтов на кадр стало бы: {adm.sum() / max(1, n):.1f} против {k.sum() / max(1, n):.1f}")
    if (adm & ~kept).sum() >= 10:
        print(f"   впущенные: медиана e {np.median(ecc[adm & ~kept]):.2f} ·"
              f" сторона {np.median(side[adm & ~kept]):.1f} px")
    if (~adm & kept).sum() >= 10:
        print(f"   отсечённые: медиана e {np.median(ecc[~adm & kept]):.2f} ·"
              f" сторона {np.median(side[~adm & kept]):.1f} px")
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
    _tgt = adm.sum() / max(1, n)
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
