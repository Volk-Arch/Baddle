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
  G — зеркало ТОЛЬКО ЦЕЛИ (`gm`, `src_phi`), среда как есть — АТТРИБУЦИЯ.

⊙ `phi_me` не зависит от цели вовсе (второй марш идёт ОТ МЕНЯ), поэтому арм G его переиспользует:
цена арма — один марш, ~8 мс из ~320 мс тика.

⭐ И разложение выходит ТОЧНЫМ, а не двоичным. Пусть `a = mean_L[r]`, `b = mean_G[r]`:

    СРЕДА  (переживает зеркало цели)  sym  = (a + b) / 2
    ЦЕЛЬ   (уходит вместе с целью)    anti = (a − b) / 2        a = sym + anti,  b = sym − anti

## ПРЕ-РЕГИСТРАЦИЯ — ЧТО КАКОЙ ИСХОД ЗНАЧИТ (объявлено ДО прогона)

  · **|anti| ≫ |sym|** ⇒ сторона принадлежит ЦЕЛИ. ШАГ 1 верен, источник строить надо;
  · **|sym| ≫ |anti|** ⇒ сторона принадлежит СРЕДЕ или СЕТКЕ и зеркало цели её не трогает.
    ШАГ 1 целится не в тот орган, и производителя курса строить РАНО — искать в цене;
  · **оба ≈ 0 на прямой** ⇒ крена в ДЕРЕВЕ нет вовсе. Числа «±0.3 со сменой знака» сняты на
    ЧЕТВЁРТОМ варианте, который откачен, — то есть принадлежали не дереву. Тогда судить нечего,
    и вопрос переезжает на поворот;
  · **смена знака от кадра к кадру** — отдельная подпись, и она читается У ЖИВОГО арма: настоящее
    требование курса на обычной дороге знака не меняет.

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
        if bM is None or bG is None:
            continue
        mean_M, _ = bM
        mean_G, _ = bG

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
        a, b = float(mean_L[r_aim]), float(mean_G[r_aim])
        out.append((nav, r_aim, a, b, float(mean_M[r_aim]),
                    float(mean_L[r_far]), float(mean_G[r_far]),
                    float(fld.aim), float(world.car_x),
                    gm_asym, has_aim, float(world.speed), float(r_far)))
    return np.asarray(out, float), chk


def _flips(v):
    """Доля соседних кадров, где знак сменился (подпись «команда меняет знак на обычной дороге»)."""
    v = v[np.abs(v) > 1e-6]
    if v.size < 2:
        return float("nan")
    return float(np.mean(np.sign(v[:-1]) != np.sign(v[1:])))


def _report(tag, arr, ia=2, ib=3):
    if not arr.size:
        print(f"  {tag:<14} кадров нет")
        return
    a, b = arr[:, ia], arr[:, ib]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if not a.size:
        print(f"  {tag:<14} конечных кадров нет")
        return
    sym, anti = 0.5 * (a + b), 0.5 * (a - b)
    s_m, a_m = float(np.mean(np.abs(sym))), float(np.mean(np.abs(anti)))
    print(f"  {tag:<14} кадров {len(a):4d} · |mean_th| живого {np.mean(np.abs(a)):.4f} "
          f"· смен знака {_flips(a):.3f} · асимметрия цели {np.mean(arr[ok][:, 9]):.4f}")
    print(f"  {'':<14} СРЕДА  |sym|  {s_m:.4f}   ЦЕЛЬ  |anti| {a_m:.4f}   "
          f"доля цели {a_m / max(a_m + s_m, 1e-12):.2f}")


def main():
    print("beam_bias — КОМУ ПРИНАДЛЕЖИТ СТОРОНА КРЕНА: ЦЕЛИ ИЛИ СРЕДЕ")
    print(f"\n{FRAMES} кадров · сиды {SEEDS} · {'город' if CITY else 'кольцо'} · "
          f"поле решается ТРИЖДЫ в одном тике, траектория не расходится\n")
    _install()
    try:
        allarr, chks = [], []
        for s in SEEDS:
            arr, chk = run_one(s)
            allarr.append(arr)
            chks.append(chk)
            print(f"сид {s}: кадров с полем {len(arr)}")
    finally:
        _uninstall()

    arr = np.concatenate([a for a in allarr if a.size], axis=0) if any(
        a.size for a in allarr) else np.zeros((0, 13))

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
    _report("ПРЯМАЯ", arr[np.abs(arr[:, 0]) <= STRAIGHT], 5, 6)
    _report("поворот", arr[np.abs(arr[:, 0]) > STRAIGHT], 5, 6)
    _report("⊕ цель кривая", asym, 5, 6)

    print(f"\n  ⊙ строка прицела: медиана {np.median(arr[:, 1]):.0f} · дальняя "
          f"{np.median(arr[:, 12]):.0f} · всего строк {int(arr[:, 1].max()) + 1}"
          f" · |aim| органа {np.mean(np.abs(arr[:, 7])):.4f} · |car_x| {np.mean(np.abs(arr[:, 8])):.3f}"
          f" · скорость {np.mean(arr[:, 11]):.2f}")
    print("\n  ⊙ Читать по пре-регистрации в докстринге: |anti| ≫ |sym| — цель, ШАГ 1 верен;")
    print("    |sym| ≫ |anti| — среда, производителя курса строить рано; оба ≈ 0 на прямой —")
    print("    крена в дереве нет, и «±0.3» принадлежало откаченному четвёртому варианту.")


if __name__ == "__main__":
    main()
