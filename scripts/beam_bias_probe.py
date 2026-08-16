"""beam_bias — У КРЕНА ЛУЧА ЕСТЬ СТОРОНА. КОМУ ОНА ПРИНАДЛЕЖИТ: ЦЕЛИ ИЛИ СРЕДЕ.

⚠⚠⚠⚠ ПОВОД — ГЕЙТ ШАГА 1, И ОТ НЕГО ЗАВИСИТ, СУЩЕСТВУЕТ ЛИ ЗАДАЧА. Четыре варианта чтений поля
отвергнуты 08-15 подряд, и удары во ВСЕХ четырёх оказались одного вида — встречка. Значит машину
уводит СТАБИЛЬНО В ОДНУ СТОРОНУ, а не разбрасывает: у крена есть сторона. Отсюда роадмап вывел
ШАГ 1 — «источник фронта есть детектор (`gm` = дальний видимый пол), и он асимметричен по
построению». Но это ВЫВОД, а не замер, и предыдущая сессия записала его последней строкой как
подозреваемого: «плотность нормируется построчно… прицел следует геометрии ЦЕЛИ, а не КОРИДОРА.
НАЧИНАТЬ С КРЕНА ЛУЧА, а не с очередного потребителя». Не исполнено.

⊗⊗ ОДНОГО ПОДОЗРЕВАЕМОГО СНЯЛА АЛГЕБРА, БЕЗ ПРОГОНА. Построчная нормировка плотности
(`_density`: `w = exp(−(tot − min_строки)/ε)`) отличается от глобальной ПОСТОЯННЫМ МНОЖИТЕЛЕМ НА
СТРОКУ, а `mean = Σ(w·θ)/Σw` его сокращает точно — как и ширина. Значит `mean_th[r]` и `wid[r]`
ТОЖДЕСТВЕННЫ при обеих нормировках, и крен из неё прийти не может. Она ненаблюдаема ровно потому,
что ни один сегодняшний потребитель не сравнивает СТРОКИ между собой (`v_plan` берёт `mean_th`
построчно, прицел — одну строку, квантили делят на `s[r]` той же строки). ⇒ это КАЛИБРОВКА, и
претензия к ней принадлежит будущему потребителю, а не нынешнему крену.

## ЧТО ЗДЕСЬ МЕРЯЕТСЯ — РАЗЛОЖЕНИЕ, А НЕ ВЕРДИКТ

Поле решается на кадре ТРИЖДЫ, в одном и том же тике, из одних и тех же цен. Траектория при этом
НЕ РАСХОДИТСЯ: субстрат едет по своему живому решению, два других считаются рядом и никуда не
подаются. Поэтому сравнение ПАРНОЕ покадрово, и разброс сидов в него не входит вовсе.

  L — живое:        `march(cv, ch, gm)` — то, чем субстрат правит;
  M — зеркало ВСЕГО (`cv`, `ch`, `gm`, `src_phi`, «моя клетка») — САМОПРОВЕРКА ПРИБОРА;
  G — зеркало ТОЛЬКО ЦЕЛИ (`gm`, `src_phi`), среда и «моя клетка» как есть;
  P — зеркало ТОЛЬКО «МОЕЙ КЛЕТКИ», цель и среда как есть.

⊙ `phi_me` не зависит от цели вовсе (второй марш идёт ОТ МЕНЯ), поэтому арм G его переиспользует.
⊙ Арм P нужен потому, что «моя клетка» сидит НА ПОЛСТОЛБЦА от оси симметрии сетки: `_xhead =
heading_frac·w − 0.5` при чётном `w` полуцелое, и `round()` сажает её сбоку. Значит `phi_me`
асимметрично ПО ПОСТРОЕНИЮ, а зеркало цели этой доли не видит вовсе.

⭐ Разложение выходит ТОЧНЫМ. Пусть `a = mean_L[r]`, `b = mean_G[r]`, `p = mean_P[r]`:

    ЦЕЛЬ    (уходит с зеркалом цели)       goal = (a − b) / 2
    ПОСАДКА (уходит с зеркалом моей клетки) seat = (a − p) / 2
    СРЕДА   ОСТАТОК                        med  = a − goal − seat

⚠ ЦЕЛЬ и ПОСАДКА — независимые ЗАМЕРЫ, каждая своим зеркалом. СРЕДА своего зеркала НЕ ИМЕЕТ и
им быть не может: зеркалить среду значит подменить настоящую дорогу. Читать её как «всё прочее».

## ПРЕ-РЕГИСТРАЦИЯ — ЧТО КАКОЙ ИСХОД ЗНАЧИТ (объявлено ДО прогона)

  · **ЦЕЛЬ велика** ⇒ сторона принадлежит источнику. ШАГ 1 верен, производителя курса строить надо;
  · **ПОСАДКА велика** ⇒ сторона есть АРТЕФАКТ РЕШЁТКИ, полстолбца посадки. Лечится посадкой, и ни
    цель, ни среда тут ни при чём — самая дешёвая из трёх починок;
  · **СРЕДА велика** ⇒ крен приходит из цены, и дальше его судит КОРРЕЛЯЦИЯ С ИСТИННОЙ КРИВИЗНОЙ:
      – `corr` высока ⇒ крен есть ЧЕСТНОЕ ЧТЕНИЕ дороги, и «крен» — неверное имя ему;
      – `corr ≈ 0` при смене знака ⇒ артефакт цены, и искать надо в `cv`/`ch`;
  · **смена знака от кадра к кадру** — подпись, читается У ЖИВОГО арма: настоящее требование курса
    на обычной дороге знака не меняет.
  · **ПРОФИЛЬ ДОЛИ ЦЕЛИ ПО СТРОКАМ** отвечает на отдельный вопрос — ДОКУДА вообще достаёт источник.
    Он же объясняет прошлый прогон: на дальней строке цель владела 0.54 крена, на строке прицела —
    0.0000, и между ними влияние падает больше чем на три порядка.

⚠⚠ САМОПРОВЕРКА, БЕЗ КОТОРОЙ НОЛЬ НЕ ЗНАЧИТ НИЧЕГО. Три штуки, и все печатаются:
  ① `_th_x` антисимметрична (`max|θ + θ[::-1]|`) — иначе зеркало не есть зеркало;
  ② арм M обязан дать `mean_M = −mean_L` С ТОЧНОСТЬЮ ФЛОАТА. Не дал — асимметрична САМА СЕТКА
     или харнесс, и читать L/G НЕЛЬЗЯ: ответ уже получен, и он про прибор;
  ③ пересчёт живого луча пробой обязан совпасть с `field.beam()` органа — иначе я мерю не то,
     чем живёт потребитель.
⊙ Бит в бит арм M не обязан: накопления идут в обратном порядке (`minimum.accumulate`,
`logaddexp.accumulate`) и норма строки суммируется иначе. Порог назван ДО прогона — 1e-9 радиана
против уровня крена в сотые доли, то есть семь порядков запаса.

⊙ ВЕЛИЧИНА НАЗВАНА ПО ПОТРЕБИТЕЛЮ: `mean_th` в РАДИАНАХ на строке прицела (`field.r_aim`), потому
что руль и взгляд живут УГЛОМ (`beam_col`: «столбец у сетчатки не значит ничего»). Строка прицела
опубликована органом сегодня — до этого выбор органа был судье невидим.
⊙ ПРЯМАЯ ДОРОГА берётся у МИРА, а не у машины: `world.nav_hint()` есть Δкурса полосы за предел
видимого, делённое на π/2. При `|nav| ≤ 1e-3` орган НЕ СТРОИТ наклон цели вовсе (`goal_phi = None`),
поэтому на прямой арм G зеркалит ровно маску, без второго асимметричного входа.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/beam_bias_probe.py
     BB_FRAMES (300) · BB_SEEDS (0,1,2) · BB_CITY=1
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

FRAMES = int(os.environ.get("BB_FRAMES", 300))
SEEDS = [int(s) for s in os.environ.get("BB_SEEDS", "0,1,2").split(",")]
CITY = os.environ.get("BB_CITY", "1") == "1"

STRAIGHT = 1e-3        # тот же порог, на котором орган решает не строить наклон цели
MIRROR_TOL = 1e-9      # ② объявлен ДО прогона: семь порядков под уровнем крена

_CAP = []


def _install():
    """Снять аргументы обоих маршей. ⚠ ПРОЗРАЧНО: обёртка зовёт оригинал и отдаёт его ответ —
    субстрат считает ровно то же, что считал бы без пробы. Это НЕ зажим."""
    import process.eye_field as EF
    if hasattr(EF, "_orig_march"):
        return
    EF._orig_march = EF.march_field

    def _wrapped(cost_v, cost_h, src_mask, **kw):
        out = EF._orig_march(cost_v, cost_h, src_mask, **kw)
        _CAP.append((cost_v, cost_h, src_mask, dict(kw), out))
        return out

    EF.march_field = _wrapped


def _uninstall():
    import process.eye_field as EF
    if hasattr(EF, "_orig_march"):
        EF.march_field = EF._orig_march
        del EF._orig_march


def _beam(tot, th_x, eps):
    """Тот же луч, что у органа (`_density` ⊕ `beam`), пересчитанный пробой — ③ сверяет их."""
    from process.affordance_field import BIG
    fin = tot < BIG / 2
    if not fin.any():
        return None
    rmin = np.where(fin, tot, np.inf).min(axis=1, keepdims=True)
    ok = np.isfinite(rmin)
    if eps <= 0.0:
        j = np.where(fin, tot, np.inf).argmin(axis=1)
        w = np.zeros_like(tot)
        w[np.arange(tot.shape[0]), j] = np.where(ok[:, 0], 1.0, 0.0)
    else:
        w = np.where(fin & ok, np.exp(-(tot - np.where(ok, rmin, 0.0)) / eps), 0.0)
    s = w.sum(axis=1)
    den = np.maximum(s, 1e-300)
    mean = (w * th_x[None, :]).sum(1) / den
    return np.where(s > 0.0, mean, np.nan), s


def _solve(march, cv, ch, mask, kw):
    return march(cv, ch, mask, **kw)


def run_one(seed: int):
    import inspect
    import process.eye_field as EF
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=CITY, seed=seed, traffic=0.4)
    steer = throttle = 0.0
    out = []
    prof = None
    chk = {"th": 0.0, "mirror": 0.0, "beam": 0.0, "n_chk": 0, "chead_off": 0.0}
    for i in range(FRAMES):
        _CAP.clear()
        nav = float(world.nav_hint())
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        _thin = (i % 3 != 0)
        kw = dict(depth=None, semantic=world.semantic, nav=nav)
        if not _thin:
            kw["frame_right"] = world.render_right()
        kw.update(depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(world.g_lat), g_lon=float(world.g_lon),
                  offroad=bool(world.offroad), skip_recall=True, dt=0.06, thin=_thin)
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0))
        throttle = float(m.get("throttle", 0.0))

        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        if fld is None or getattr(fld, "phi", None) is None:
            continue
        goals = [c for c in _CAP if c[3].get("down", True)]
        mes = [c for c in _CAP if not c[3].get("down", True)]
        if not goals or not mes:
            continue
        cv, ch, gm, kw_g, phi_L = goals[-1]
        _cv2, _ch2, me_mask, kw_m, phi_me = mes[-1]
        if phi_L is not fld.phi or phi_me is not getattr(fld, "phi_me", None):
            continue                       # снятое не есть то, чем правил орган — кадр не читаем
        th = np.asarray(fld._th_x, float)
        eps = float(fld.eps)
        if prof is None:
            prof = [np.zeros(phi_L.shape[0]) for _ in range(4)]
        r_aim = int(getattr(fld, "r_aim", phi_L.shape[0] - 1))

        # ① зеркало есть зеркало только при антисимметричной оси углов
        chk["th"] = max(chk["th"], float(np.max(np.abs(th + th[::-1]))))
        chk["chead_off"] = max(chk["chead_off"],
                               abs(float(fld._chead) - 0.5 * (len(th) - 1)))

        tot_L = phi_L + phi_me
        bL = _beam(tot_L, th, eps)
        if bL is None:
            continue
        mean_L, _s_L = bL

        # ③ пересчёт обязан совпасть с органом
        org = fld.beam()
        if org is not None:
            _mo = np.asarray(org[0], float)
            _both = np.isfinite(_mo) & np.isfinite(mean_L)
            if _both.any():
                chk["beam"] = max(chk["beam"],
                                  float(np.max(np.abs(_mo[_both] - mean_L[_both]))))

        sp = kw_g.get("src_phi", None)
        kw_gm = dict(kw_g)
        kw_gm["src_phi"] = None if sp is None else np.asarray(sp)[:, ::-1]

        # M — зеркало ВСЕГО: самопроверка, обязана дать ровно −mean_L
        phi_M = _solve(EF._orig_march, cv[:, ::-1], ch[:, ::-1], gm[:, ::-1], kw_gm)
        phi_me_M = _solve(EF._orig_march, cv[:, ::-1], ch[:, ::-1], me_mask[:, ::-1], kw_m)
        bM = _beam(phi_M + phi_me_M, th, eps)

        # G — зеркало ТОЛЬКО цели: среда как есть, `phi_me` от цели не зависит
        phi_G = _solve(EF._orig_march, cv, ch, gm[:, ::-1], kw_gm)
        bG = _beam(phi_G + phi_me, th, eps)
        # P — зеркало ТОЛЬКО «моей клетки»: цель и среда как есть. Тем же приёмом отделяет ПОСАДКУ
        # источника «от меня» — она сидит на полстолбца от оси симметрии сетки, и зеркало цели
        # этой доли не видит вовсе. Вместе три арма дают разложение на ЦЕЛЬ · ПОСАДКУ · СРЕДУ.
        phi_me_P = _solve(EF._orig_march, cv, ch, me_mask[:, ::-1], kw_m)
        bP = _beam(phi_L + phi_me_P, th, eps)
        if bM is None or bG is None or bP is None:
            continue
        mean_M, _ = bM
        mean_G, _ = bG
        mean_P, _ = bP

        _f = np.isfinite(mean_L) & np.isfinite(mean_M)
        if _f.any():
            chk["mirror"] = max(chk["mirror"], float(np.max(np.abs(mean_L[_f] + mean_M[_f]))))
            chk["n_chk"] += 1

        # ⚠⚠ БЕЗ ЭТОГО НОЛЬ ЛГАЛ БЫ. На прямой пустой дороге дальний видимый пол вполне может быть
        # СИММЕТРИЧЕН сам по себе — тогда зеркало есть ТОЖДЕСТВО, `anti` ноль ПО ПОСТРОЕНИЮ, и
        # читалось бы это как «цель невиновна». Асимметрия цели меряется и делит кадры.
        gm_asym = float(np.mean(gm != gm[:, ::-1]))
        # ⚠ И строка прицела бывает СВОЕЙ СОБСТВЕННОЙ (`r_aim == cr`): ветка прицела не зашла,
        # прицела в кадре нет вовсе, и крен на ней есть крен «под бампером», а не команда.
        cr = phi_L.shape[0] - 1
        has_aim = float(r_aim != cr)
        _fin_rows = np.flatnonzero(np.isfinite(mean_L))
        r_far = int(_fin_rows.min()) if _fin_rows.size else cr
        # ПРОФИЛЬ ПО СТРОКАМ — докуда вообще достаёт источник. Копится по всем кадрам, потому что
        # вопрос «на какой строке цель перестаёт доходить» есть свойство ТРАКТА, а не кадра.
        _pg = np.abs(0.5 * (mean_L - mean_G))
        _pp = np.abs(0.5 * (mean_L - mean_P))
        _ps = np.abs(mean_L) - np.nan_to_num(_pg) - np.nan_to_num(_pp)
        _msk = np.isfinite(mean_L) & np.isfinite(mean_G) & np.isfinite(mean_P)
        prof[0][_msk] += _pg[_msk]
        prof[1][_msk] += _pp[_msk]
        prof[2][_msk] += np.abs(_ps[_msk])
        prof[3][_msk] += 1.0

        a, b = float(mean_L[r_aim]), float(mean_G[r_aim])
        out.append((nav, r_aim, a, b, float(mean_M[r_aim]),
                    float(mean_L[r_far]), float(mean_G[r_far]),
                    float(fld.aim), float(world.car_x),
                    gm_asym, has_aim, float(world.speed), float(r_far),
                    float(mean_P[r_aim]), float(mean_P[r_far])))
    return np.asarray(out, float), chk, prof


def _flips(v):
    """Доля соседних кадров, где знак сменился (подпись «команда меняет знак на обычной дороге»)."""
    v = v[np.abs(v) > 1e-6]
    if v.size < 2:
        return float("nan")
    return float(np.mean(np.sign(v[:-1]) != np.sign(v[1:])))


def _corr(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    ok = np.isfinite(u) & np.isfinite(v)
    u, v = u[ok] - np.mean(u[ok]), v[ok] - np.mean(v[ok])
    d = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / d) if d > 1e-30 else float("nan")


def _report(tag, arr, ia=2, ib=3, ip=13):
    """Три доли одного крена. ⚠ ЦЕЛЬ и ПОСАДКА мерены КАЖДАЯ СВОИМ ЗЕРКАЛОМ и потому независимы;
    СРЕДА есть ОСТАТОК (`живое − цель − посадка`) и своего зеркала не имеет — зеркалить среду
    нельзя, она несёт настоящую дорогу. Читать её как «всё прочее», а не как замер."""
    if not arr.size:
        print(f"  {tag:<14} кадров нет")
        return
    a, b, p = arr[:, ia], arr[:, ib], arr[:, ip]
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(p)
    if not ok.any():
        print(f"  {tag:<14} конечных кадров нет")
        return
    a, b, p, sub = a[ok], b[ok], p[ok], arr[ok]
    goal, seat = 0.5 * (a - b), 0.5 * (a - p)
    med = a - goal - seat
    g_m, s_m, m_m = (float(np.mean(np.abs(goal))), float(np.mean(np.abs(seat))),
                     float(np.mean(np.abs(med))))
    tot = max(g_m + s_m + m_m, 1e-12)
    print(f"  {tag:<14} кадров {len(a):4d} · |mean_th| живого {np.mean(np.abs(a)):.4f} "
          f"· смен знака {_flips(a):.3f} · corr с кривизной дороги {_corr(a, sub[:, 0]):+.3f}")
    print(f"  {'':<14} ЦЕЛЬ {g_m:.4f} ({g_m / tot:.0%})   ПОСАДКА {s_m:.4f} ({s_m / tot:.0%})   "
          f"остаток-СРЕДА {m_m:.4f} ({m_m / tot:.0%})")


def main():
    print("beam_bias — КОМУ ПРИНАДЛЕЖИТ СТОРОНА КРЕНА: ЦЕЛИ ИЛИ СРЕДЕ")
    print(f"\n{FRAMES} кадров · сиды {SEEDS} · {'город' if CITY else 'кольцо'} · "
          f"поле решается ТРИЖДЫ в одном тике, траектория не расходится\n")
    _install()
    try:
        allarr, chks, profs = [], [], []
        for s in SEEDS:
            arr, chk, prof = run_one(s)
            allarr.append(arr)
            chks.append(chk)
            if prof is not None:
                profs.append(prof)
            print(f"сид {s}: кадров с полем {len(arr)}")
    finally:
        _uninstall()

    arr = np.concatenate([a for a in allarr if a.size], axis=0) if any(
        a.size for a in allarr) else np.zeros((0, 15))

    print("\n⚠ САМОПРОВЕРКА ПРИБОРА — без неё ноль не значит ничего")
    th_e = max(c["th"] for c in chks)
    mi_e = max(c["mirror"] for c in chks)
    bm_e = max(c["beam"] for c in chks)
    ch_e = max(c["chead_off"] for c in chks)
    n_ch = sum(c["n_chk"] for c in chks)
    print(f"  ① ось углов антисимметрична  max|θ + θ[::-1]| = {th_e:.3e}")
    print(f"     «моя клетка» от центра     |chead − (w−1)/2| = {ch_e:.3f} столбца")
    print(f"  ② зеркало ВСЕГО = −живое     max|mean_L + mean_M| = {mi_e:.3e} "
          f"(порог {MIRROR_TOL:.0e}, кадров {n_ch})")
    print(f"  ③ мой луч = луч органа       max|Δmean| = {bm_e:.3e}")
    ok = (th_e < MIRROR_TOL) and (mi_e < MIRROR_TOL) and (bm_e < MIRROR_TOL)
    if not ok:
        print("\n  ⊗⊗⊗⊗ ПРИБОР НЕ ПРОШЁЛ САМОПРОВЕРКУ. Читать L/G НЕЛЬЗЯ — ответ уже получен, и он")
        print("       про СЕТКУ, а не про цель: если зеркало всего не даёт ровно −живое, сторона")
        print("       живёт в самой решётке, и ни цель, ни среда тут ни при чём.")

    if not arr.size:
        print("\nкадров с полем нет — читать нечего")
        return

    live = arr[arr[:, 10] > 0.5]        # ветка прицела зашла: строка прицела не есть моя своя
    asym = arr[arr[:, 9] > 0.0]         # у цели ЕСТЬ сторона — иначе зеркало есть тождество
    both = arr[(arr[:, 10] > 0.5) & (arr[:, 9] > 0.0)]
    print(f"\n⊙ ОТБОР: прицел жив в {len(live)}/{len(arr)} кадрах · цель асимметрична в "
          f"{len(asym)}/{len(arr)} · оба {len(both)}")
    print(f"  ⚠ где цель симметрична, зеркало ТОЖДЕСТВЕННО и `anti` ноль ПО ПОСТРОЕНИЮ — "
          f"эти кадры о вине цели не говорят ничего")

    print(f"\n⊙ РАЗЛОЖЕНИЕ НА СТРОКЕ ПРИЦЕЛА (радианы) — только кадры с живым прицелом")
    _report("ПРЯМАЯ", live[np.abs(live[:, 0]) <= STRAIGHT] if live.size else live)
    _report("поворот", live[np.abs(live[:, 0]) > STRAIGHT] if live.size else live)
    _report("⊕ цель кривая", both)

    print(f"\n⊙ ТО ЖЕ НА САМОЙ ДАЛЬНЕЙ СТРОКЕ ЛУЧА — читается всегда, прицела не требует")
    _report("ПРЯМАЯ", arr[np.abs(arr[:, 0]) <= STRAIGHT], 5, 6, 14)
    _report("поворот", arr[np.abs(arr[:, 0]) > STRAIGHT], 5, 6, 14)
    _report("⊕ цель кривая", asym, 5, 6, 14)

    if profs:
        n = min(len(p[3]) for p in profs)
        pg = sum(p[0][:n] for p in profs)
        pp = sum(p[1][:n] for p in profs)
        pm = sum(p[2][:n] for p in profs)
        cnt = np.maximum(sum(p[3][:n] for p in profs), 1.0)
        pg, pp, pm = pg / cnt, pp / cnt, pm / cnt
        share = pg / np.maximum(pg + pp + pm, 1e-12)
        print("\n⊙ ДОКУДА ДОСТАЁТ ИСТОЧНИК — доля ЦЕЛИ в крене по строкам "
              "(строка 0 = даль, последняя = бампер)")
        step = max(1, n // 12)
        head = "    строка "
        line = "  доля цели "
        for r in range(0, n, step):
            head += f"{r:>6d}"
            line += f"{share[r]:>6.2f}"
        print(head)
        print(line)
        _live = np.flatnonzero(share > 0.05)
        print(f"  ⊙ доля цели падает ниже 5% начиная со строки "
              f"{int(_live.max()) + 1 if _live.size else 0} из {n}")

    print(f"\n  ⊙ строка прицела: медиана {np.median(arr[:, 1]):.0f} · дальняя "
          f"{np.median(arr[:, 12]):.0f} · всего строк {int(arr[:, 1].max()) + 1}"
          f" · |aim| органа {np.mean(np.abs(arr[:, 7])):.4f} · |car_x| {np.mean(np.abs(arr[:, 8])):.3f}"
          f" · скорость {np.mean(arr[:, 11]):.2f}")
    print("\n  ⊙ Читать по пре-регистрации в докстринге: ЦЕЛЬ велика — ШАГ 1 верен; ПОСАДКА велика —")
    print("    артефакт решётки, полстолбца, самая дешёвая починка; СРЕДА велика — судить её")
    print("    КОРРЕЛЯЦИЕЙ С КРИВИЗНОЙ: высока — крен честен и назван неверно, около нуля при")
    print("    смене знака — артефакт цены.")


if __name__ == "__main__":
    main()
