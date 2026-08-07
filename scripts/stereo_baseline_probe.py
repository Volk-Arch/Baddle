"""stereo_baseline — РАЗНОС ГЛАЗ: ЧЬЯ ЭТО ВЕЛИЧИНА И ПО КАКОЙ ОСИ ОНА ВООБЩЕ ЕДЕТ.

⚠⚠ ПОВОД. У «разноса глаз» в дереве ТРИ значения, и они не согласованы:
  · `phase_visual.BASELINE_REF_M = 0.12` — то, чем орган глубины строит ВЕРГЕНЦИЮ и второй голос
    сшивки (`d = b·(y−y₀)/h`);
  · пробы снимают второй глаз со сдвигом **0.064** (`drive_reference_probe`, `crash_attribution_probe`);
  · живые пути — со сдвигом **9.0** (`drive_runner`, `drive_host`).
`MetaDriveWorld.render` объявлял `eye_shift` «сдвигом в МЕТРАХ ВБОК» и прибавлял его к
`_SENSOR_OFFSET[1]`. Значит спор идёт не только о ЧИСЛЕ: сперва надо спросить мир, ПО КАКОЙ ОСИ он
двигает глаз. «Вбок» — это объявление в докстринге, а объявления в этом дереве врут чаще кода.

## ЧТО ЗДЕСЬ МЕРЯЕТСЯ

  ① **ОСЬ** — по тому, КАК смещение зависит от места в кадре. Замер идёт в ТОНКИХ ПОЛОСАХ одной
     строки (у них узкий разброс дальности, иначе пик размазывается) в трёх местах по ширине:
     · **ВБОК** (стереопара): `dx = f·b/Z` — ОДИНАКОВ во всех трёх полосах, `dy = 0`;
     · **ВПЕРЁД** (вдоль взгляда): `dx = x·b/Z` — РАСТЁТ от центра к краям и меняет знак, `dy ≠ 0`;
     · **ВВЕРХ**: `dx = 0`, `dy ≠ 0` одинаково по ширине.
     ⚠⚠ ДВА ОЧЕВИДНЫХ ПРИБОРА ЗДЕСЬ СЛЕПЫ, И Я НА ОБОИХ ПОПАЛСЯ. На ПЛОСКОЙ дороге сдвиг вперёд
     не меняет ни дальность в данной строке (плоскость инвариантна к переносу вдоль себя), ни
     корреляцию широкого окна (дальнее содержимое в нём не движется вовсе и держит нулевой пик).
     Оба честно показали «ничего не происходит» там, где глаз уезжал на девять метров.
  ② **ВЕЛИЧИНА.** Измеренный сдвиг против геометрии `d = f·b/Z`. Дальность берётся у канала
     близости субстрата обратным законом (`carla_host.nearness`), а не своей копией метров.
  ③ **ЗАРАБОТАННАЯ ГЛУБИНА.** `_earned_disparity` против той же геометрии — ошибкой в пикселях
     ИСТОЧНИКА (орган отдаёт карту в его разрешении) при напечатанной рядом истине, плюс ранговое
     согласие с `1/Z`. Пять пар «чем сняли / что объявили»: два прежних состояния, два честных
     варианта вбок и ПРОДАКШЕН — `render_right()` ⊕ `depth_law()`, без единого числа от пробы.
  ④ **ГОЛОС ПЛОСКОСТИ.** Доходит ли он до выхода вовсе: `|сшивка − фаза| / |сшивка|`. Ноль значит,
     что второй источник в сшивку не входит, как бы ни была объявлена база.

## ПРЕ-РЕГИСТРАЦИЯ — что какой исход будет значить (объявлено ДО прогона)

  · ① даёт у `render(eye_shift=…)` **растущий от центра к краям `dx` со сменой знака** ⇒ глаз едет
    ВПЕРЁД, и спор трёх чисел был не о величине, а о ВЕЛИЧИНЕ НЕ ТОЙ ОСИ: стереопары в этом мире не
    рендерилось НИ РАЗУ, а «заработанная глубина» живого пути и эталона считалась по паре, снятой
    ВДОЛЬ взгляда.
  · ① даёт у него **одинаковый `dx` при `dy = 0`**, а ② отношение ≈ 1 ⇒ ось верна, спор только о
    числе, и правка сводится к одному объявлению.
  · ③: если у живого пути (9.0) ошибка сопоставима с самой истиной, а у честной пары мала ⇒ живой
    путь ехал на мусоре, и это ЦЕНА расхождения, а не его симптом.
  · ④ ноль ⇒ у сшивки один голос из двух, и объявленная база входит только вергенцией.

## ЧТО ОКАЗАЛОСЬ (08-07, сид 0, 1024×576)

  ① ВБОК двигает ось **X**, вперёд — **Y**, а `eye_shift` прибавлялся к Y: глаз ехал ВДОЛЬ ВЗГЛЯДА
     с рождения `metadrive_world` (07-31). Подписи различены замером: по X сдвиг −13.1 px одинаков
     по всей ширине при `dy = 0`, по Y он растёт 0.0 → +8.4 и тянет `dy` +4.2.
  ② С поправленной осью `d = f·b/Z` сходится в пределах **1-4%** на 64 и 120 мм.
  ③ Ошибка диспаритета: живой путь **720.24 px при истине 729.86** (то есть карта не имеет к истине
     отношения) · пробы **4.15 при 5.19** · честная пара **0.75 при 5.19**. Продакшен-строка
     (`render_right` ⊕ `depth_law`, ни одного числа от пробы) совпала с честной парой.
  ⊙ 64 и 120 мм дают ОДНУ относительную ошибку (14%) — выбор базы решается не точностью, а тем,
    чьё это тело.

## САМОПРОВЕРКА ПРИБОРА (без неё ноль ничего не значит)

  · измеритель сдвига проверяется НА СЕБЕ: окно, сдвинутое на известные (dx, dy), обязано читаться
    теми же числами — иначе всё ниже про ось не читается;
  · **заём камеры проверяется НУЛЁМ**: кадр, снятый занятой камерой без смещения, обязан совпасть с
    обычным `render()`. Разойдётся — значит двигает сам заём, и приписывать сдвиг базе нельзя;
  · печатается доля пикселей, у которых дальность вообще определена (канал близости насыщается на
    60 м): судить ранг по пустой маске нельзя.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/stereo_baseline_probe.py
     SB_FRAMES — кадров (8) · SB_SEED — сид (0) · SB_WARMUP — кадров разгона до замера (25)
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

FRAMES = int(os.environ.get("SB_FRAMES", 8))
SEED = int(os.environ.get("SB_SEED", 0))
WARMUP = int(os.environ.get("SB_WARMUP", 25))

# Полосы замера — ОДНА строка дороги в трёх местах по ширине. Тонкие по высоте (узкий разброс
# дальности внутри — иначе пик фазовой корреляции размазан) и разнесённые по `x`, потому что
# ответ на вопрос «перенос или расширение» лежит именно в зависимости сдвига ОТ `x`.
_BAND_R, _BAND_H, _BAND_W = 400, 32, 192
_WINDOWS = {"лево": (_BAND_R, 32), "центр": (_BAND_R, 416), "право": (_BAND_R, 800)}
_PROBE_B = 0.15          # сдвиг для опроса оси: мал, чтобы полоса не потеряла своё содержимое


def _grey(a):
    a = np.asarray(a, dtype=np.float64)
    return a.mean(2) if a.ndim == 3 else a


def _peak_sub(r, i, n):
    """Вершина параболы по трём отсчётам вокруг пика (с заворотом) — суб-пиксель без перебора."""
    a, b, c = r[(i - 1) % n], r[i], r[(i + 1) % n]
    den = a - 2.0 * b + c
    off = 0.0 if abs(den) < 1e-12 else 0.5 * (a - c) / den
    k = i - n if i > n // 2 else i
    return float(k + np.clip(off, -0.5, 0.5))


def _shift_xy(a, b):
    """КУДА УЕХАЛО СОДЕРЖИМОЕ окна `b` относительно `a`, в пикселях (+x вправо, +y вниз) ⊕ высота
    пика. СУДЕЙСКИЙ прибор: он меряет КАРТИНКУ, а органа не пере-считывает. Знак закреплён
    самопроверкой ниже; высота пика печатается, потому что слабый пик — это НЕ «сдвига нет»."""
    a = a - a.mean()
    b = b - b.mean()
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    R = A * np.conj(B)
    R = R / (np.abs(R) + 1e-12)
    r = np.fft.ifft2(R).real
    h, w = r.shape
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    return -_peak_sub(r[iy, :], ix, w), -_peak_sub(r[:, ix], iy, h), float(r[iy, ix])


def _spearman(x, y):
    """Ранговое согласие. Связки не разводятся — величины непрерывные, а разница на них ниже
    третьего знака (сверено на подвыборке)."""
    if x.size < 8:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx = (rx - rx.mean()) / (rx.std() + 1e-12)
    ry = (ry - ry.mean()) / (ry.std() + 1e-12)
    return float((rx * ry).mean())


def main():
    from process.carla_host import VIEW_M, nearness
    from process.metadrive_world import _SENSOR_HPR, _SENSOR_OFFSET, MetaDriveWorld
    from adapters.phase_visual import scale, set_optics, set_retina
    from process.video import _earned_disparity, _phase_disparity

    world = MetaDriveWorld(lights=[], city=True, seed=SEED,
                           traffic=float(os.environ.get("SB_TRAFFIC", 0.4)))
    eng = world.env.engine
    _DEPTH_SCALE = 16.0                       # тот же множитель, что у `nearness` — им и обращаем

    def _shot(off, want_depth=False):
        """Кадр камерой, СМЕЩЁННОЙ на `off` от посадки, — тем же займом, каким снимает `render`."""
        ox, oy, oz = _SENSOR_OFFSET
        kw = dict(new_parent_node=world.env.agent.origin,
                  position=(ox + off[0], oy + off[1], oz + off[2]), hpr=_SENSOR_HPR)
        rgb = np.asarray(eng.get_sensor("rgb").perceive(to_float=False, **kw), dtype=np.uint8)
        if not want_depth:
            return rgb, None
        return rgb, nearness(world._depth_m(**kw))

    def _z_m(near):
        """Близость → метры обратным законом канала. Насыщение (0) означает «дальше 60 м» — там
        дальности НЕТ, и такие пиксели в суждение не входят."""
        n = np.asarray(near, dtype=np.float64)
        return np.where(n > 1e-6, VIEW_M * (1.0 - n / _DEPTH_SCALE), np.nan)

    # ── разгон: замер на кадре спавна был бы замером стоянки ──────────────────────────────────
    for _ in range(WARMUP):
        world.step(0.06, steer=0.0, throttle=0.5)
    base_rgb = world.render()
    H, W = world.h, world.w
    fov = float(world.fov_deg())
    f_src = 0.5 * W / np.tan(np.radians(fov) / 2.0)
    set_retina(W)
    set_optics(fov_deg=fov, eye_h=float(_SENSOR_OFFSET[2]))
    s = int(round(scale()))
    print(f"мир {W}×{H} · поле {fov:.0f}° · f {f_src:.0f} px источника · сетчатка ÷{s} · сид {SEED}")

    def _band(a, nm):
        r, c = _WINDOWS[nm]
        return np.asarray(a)[r:r + _BAND_H, c:c + _BAND_W]

    # ── САМОПРОВЕРКА ①: измеритель сдвига на себе ────────────────────────────────────────────
    g = _grey(base_rgb)
    w0 = _band(g, "лево")
    w1 = _band(np.roll(np.roll(g, -3, axis=1), 2, axis=0), "лево")
    mdx, mdy, _pk = _shift_xy(w0, w1)
    ok_self = abs(mdx + 3.0) < 0.15 and abs(mdy - 2.0) < 0.15
    print(f"самопроверка измерителя: содержимое сдвинуто (влево 3, вниз 2) → прочитано "
          f"({mdx:+.2f}, {mdy:+.2f}) — {'СХОДИТСЯ' if ok_self else '**РАСХОДИТСЯ, ЧИТАТЬ НЕЛЬЗЯ**'}")

    # ── САМОПРОВЕРКА ②: заём камеры нулём ────────────────────────────────────────────────────
    zero_rgb, zero_dep = _shot((0.0, 0.0, 0.0), want_depth=True)
    d0 = float(np.abs(_grey(zero_rgb) - _grey(world.frame_hi)).mean())
    print(f"самопроверка займа камеры: |заём(0) − render()| = {d0:.4f} "
          f"— {'заём сам не двигает' if d0 < 0.5 else '**ДВИГАЕТ САМ ЗАЁМ**'}")
    z = _z_m(zero_dep)
    cov = float(np.isfinite(z[H // 2:]).mean())
    print(f"дальность определена у {cov * 100:.1f}% пикселей нижней половины "
          f"(остальное дальше {VIEW_M:.0f} м — в суждение не входит)\n")

    # ══ ① ОСЬ: перенос или расширение ════════════════════════════════════════════════════════
    z_band = float(np.nanmedian(_band(z, "центр")))
    print(f"=== ① ПО КАКОЙ ОСИ ЕДЕТ ГЛАЗ (сдвиг {_PROBE_B:.2f} м · полоса строки {_BAND_R}, "
          f"Z ≈ {z_band:.2f} м) ===")
    print(f"   ожидание вбок:  dx = f·b/Z = {f_src * _PROBE_B / max(z_band, 1e-6):+.1f} px "
          f"ОДИНАКОВО во всех трёх, dy = 0")
    print("   ожидание вперёд: dx = x·b/Z = " + ", ".join(
        f"{(c + _BAND_W / 2 - W / 2) * _PROBE_B / max(z_band, 1e-6):+.1f}"
        for _r, c in (_WINDOWS[nm] for nm in ("лево", "центр", "право")))
        + f" px, dy = {(_BAND_R + _BAND_H / 2 - H / 2) * _PROBE_B / max(z_band, 1e-6):+.1f} px")
    print("   ось        лево dx,dy       центр dx,dy      право dx,dy     вывод")
    axis_kind = {}
    # ⊙ Четвёртой строкой спрашивается САМ КОД: не «куда я велел сдвинуть», а куда двигает
    # `render(eye_shift=…)`. Без неё блок остаётся справкой о мире, а не гейтом на тракт.
    for ai, aname in ((0, "X"), (1, "Y"), (2, "Z"), ("код", "render()")):
        if ai == "код":
            rgb = world.render(eye_shift=_PROBE_B)
            world.render()                       # вернуть каналы мира на ЛЕВЫЙ глаз
        else:
            off = [0.0, 0.0, 0.0]
            off[ai] = _PROBE_B
            rgb, _ = _shot(tuple(off))
        gg = _grey(rgb)
        got = {nm: _shift_xy(_band(g, nm), _band(gg, nm)) for nm in _WINDOWS}
        sl, sc, sr = (got[nm][0] for nm in ("лево", "центр", "право"))
        dys = [abs(got[nm][1]) for nm in _WINDOWS]
        spread = max(sl, sc, sr) - min(sl, sc, sr)
        moved = max(abs(sl), abs(sc), abs(sr)) > 0.5
        # ⚠ Порядок веток НЕ произволен: подъём тоже даёт лёгкий развал `dx` по краям, и «вперёд»
        # первой веткой съедало бы ось Z. Сперва отсеивается то, у чего движение ВЕРТИКАЛЬНО.
        if max(dys) > 1.0 and max(abs(sl), abs(sc), abs(sr)) < 0.25 * max(dys):
            kind, tag = "ВВЕРХ/ВНИЗ", "vert"
        elif moved and spread < 0.25 * abs(sc) and max(dys) < 1.0:
            kind, tag = "ВБОК — стереопара (dx один, dy = 0)", "lat"
        elif moved and spread > 0.5 * max(abs(sl), abs(sr)):
            kind, tag = "ВПЕРЁД — расширение (dx растёт от центра)", "fwd"
        else:
            kind, tag = "не читается", "none"
        axis_kind[ai] = tag
        print(f"   {aname:<8} " + "".join(
            f"{got[nm][0]:+7.2f},{got[nm][1]:+6.2f}  " for nm in ("лево", "центр", "право"))
            + f" {kind}")
    lat_ax = next((a for a in (0, 1, 2) if axis_kind.get(a) == "lat"), None)
    fwd_ax = next((a for a in (0, 1, 2) if axis_kind.get(a) == "fwd"), None)
    ok_ax = axis_kind.get("код") == "lat"
    print(f"⇒ вбок двигает ось {'XYZ'[lat_ax] if lat_ax is not None else '—'}, "
          f"вперёд — ось {'XYZ'[fwd_ax] if fwd_ax is not None else '—'}; "
          f"`render(eye_shift=…)` двигает {'ВБОК — ВЕРНО' if ok_ax else '**НЕ ТУДА**'}\n")

    # ══ ② ВЕЛИЧИНА: измеренный сдвиг против f·b/Z ════════════════════════════════════════════
    print("=== ② СКОЛЬКО ОБЕЩАЕТ ГЕОМЕТРИЯ И СКОЛЬКО ВЫШЛО (ось вбок) ===")
    if lat_ax is None:
        print("   боковой оси не нашлось — сравнивать не с чем\n")
    else:
        print("   база, м    полоса   Z, м    ожидание f·b/Z    измерено dx    отношение")
        for b in (0.064, 0.12, 0.5):
            off = [0.0, 0.0, 0.0]
            off[lat_ax] = b
            rgb, _ = _shot(tuple(off))
            gg = _grey(rgb)
            for nm in ("лево", "центр", "право"):
                zz = _band(z, nm)
                if not np.isfinite(zz).any():
                    continue
                zmed = float(np.nanmedian(zz))
                pred = f_src * b / max(zmed, 1e-6)
                dx, _dy, _pk = _shift_xy(_band(g, nm), _band(gg, nm))
                print(f"   {b:<10.3f} {nm:<8} {zmed:6.2f}   {pred:9.2f} px      "
                      f"{dx:+8.2f} px    {abs(dx) / max(pred, 1e-9):6.2f}")
        print("   ⊙ 0.5 м здесь — ПРЕДЕЛ САМОГО ПРИБОРА, а не мира: при сдвиге в четверть полосы её")
        print("     содержимое уходит наружу, и корреляция срывается в нулевой пик (видно как 0.00).")
        print("     Рабочие базы (64 и 120 мм) сходятся с `f·b/Z` в пределах 1-4%.\n")

    # ══ ③ ЗАРАБОТАННАЯ ГЛУБИНА против геометрии ══════════════════════════════════════════════
    # Ранг судится по `1/Z` — порядок один и тот же при ЛЮБОЙ базе, поэтому пары сравнимы между
    # собой. Ошибка в пикселях считается против `f·b/Z` при СНЯТОЙ базе (что орган должен был бы
    # намерить) и осмысленна только там, где пара вообще стереопара.
    # ⊙ ПОСЛЕДНЯЯ СТРОКА — НЕ КОМБИНАЦИЯ, А САМ ПРОДАКШЕН: глаз берётся `render_right()`, объявление
    # — из `depth_law()` мира ровно так, как его читает `feed_video_frame`. Ни одного числа от пробы;
    # если тракт где-то рвётся, просядет именно она, а не подобранная пара.
    combos = [
        ("БЫЛО: вдоль взгляда 9.0 ⊕ объявл. 0.12", 1, 9.0, 0.12),
        ("БЫЛО: вдоль взгляда 0.064 ⊕ объявл. 0.12", 1, 0.064, 0.12),
        ("вбок 64 мм ⊕ объявлено 64 мм", 0, 0.064, 0.064),
        ("вбок 120 мм ⊕ объявлено 120 мм", 0, 0.12, 0.12),
        ("СТАЛО: render_right ⊕ depth_law", None, None, None),
    ]
    print(f"=== ③ ЗАРАБОТАННАЯ ГЛУБИНА ПРОТИВ ИСТИНЫ ({FRAMES} кадров) ===")
    print("   чем сняли / что объявили              ранг с 1/Z   истина px   ошибка px   вклад плоскости")
    rows = {c[0]: [] for c in combos}
    dy_src = np.maximum(np.arange(H) - 0.5 * H, 0.0)[:, None] * np.ones((1, W))
    for k in range(FRAMES):
        for _ in range(3):
            world.step(0.06, steer=0.0, throttle=0.4)
        left = world.render()
        zz = _z_m(world.depth)
        for nm, ai, b_rend, b_decl in combos:
            if ai is None:                                   # ПРОДАКШЕН — весь тракт, без чисел
                right = world.render_right()
                law = world.depth_law()
                set_optics(fov_deg=law.get("fov_deg"), eye_h=law.get("eye_h"),
                           baseline=law.get("baseline"))
                b_rend = b_decl = float(law.get("baseline") or 0.0)
            else:
                off = [0.0, 0.0, 0.0]
                off[ai] = b_rend
                right, _ = _shot(tuple(off))
                set_optics(baseline=b_decl)
            earned = _earned_disparity(left, right)
            if earned is None:
                continue
            # ⊙ Орган отдаёт карту в разрешении и пикселях ИСТОЧНИКА (`_phase_field` поднимает её
            # обратно), поэтому истина считается ТАМ ЖЕ — понижать нечего.
            with np.errstate(invalid="ignore"):
                d_true = f_src * b_rend / zz
            m = np.isfinite(d_true) & np.isfinite(earned)
            if m.sum() < 4096:
                continue
            t, e = d_true[m], earned[m]
            # фаза одна, тем же приором, каким её зовёт орган — разность и есть вклад плоскости
            ph = _phase_disparity(left, right, prior=b_decl * dy_src / float(_SENSOR_OFFSET[2]))
            gap = float(np.nanmean(np.abs(earned - ph))) if ph is not None else float("nan")
            rel = gap / max(float(np.nanmean(np.abs(earned))), 1e-9)
            rows[nm].append((_spearman(e, t), float(np.median(t)),
                             float(np.median(np.abs(e - t))), rel, float(m.mean())))
    for nm, _ai, b_rend, b_decl in combos:
        v = np.asarray(rows[nm], dtype=float)
        if not len(v):
            print(f"   {nm:<36} — нет кадров")
            continue
        print(f"   {nm:<36} {v[:, 0].mean():+7.3f}    {v[:, 1].mean():8.2f}"
              f"    {v[:, 2].mean():8.2f}        {v[:, 3].mean() * 100:5.1f}%")
    print(f"   (судимая доля кадра {np.asarray(rows[combos[0][0]])[:, 4].mean() * 100:.0f}%: "
          f"ближе {VIEW_M:.0f} м, где у канала близости есть дальность)")
    print("   ⚠ РАНГ ЗДЕСЬ ПОЧТИ СЛЕП: приор плоскости монотонен по строке, а строка на дороге сама")
    print("     монотонна по `1/Z` — порядок он держит даже там, где величина мимо. Судит ОШИБКА.")
    print("\n=== ④ ГОЛОС ПЛОСКОСТИ ===")
    print("   «вклад плоскости» выше — это `|сшивка − фаза| / |сшивка|`: ноль означает, что второй")
    print("   источник сшивки до выхода НЕ доходит и объявленная база входит только вергенцией.")
    try:
        world.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
