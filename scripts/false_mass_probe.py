"""ДОКУДА КАНАЛ ВПРАВЕ ГОВОРИТЬ — чем отделяется ВЫДУМАННАЯ масса от ПОДТВЕРЖДЁННОЙ.

⊗⊗⊗⊗ ПОВОД (замер 08-07). Цепочка удара обратна опасению: канал ВЫДУМЫВАЕТ массу (6.79% в
коридоре при 0.00% у истины) → поле честно тормозит → машина ВСТАЁТ посреди дороги → трафик её
бьёт. Ложная масса локализована: лежит в ВЕРХНЕЙ ТРЕТИ области земли (ниже середины — 0.0%
вообще), 94.4% её — связные пробеги ДЛИННЕЕ ВОСЬМИ строк. Это СТРУКТУРА, а не рябь; две гипотезы
(«шум ниже разрешения», «изолированные выбросы») отброшены замером.

⊗⊗ И ОДНА СТРОКА ЭТОГО ПОВОДА БЫЛА НЕВЕРНА — «рождена на 100% гейтом `mass = excess > gate`».
Замер снят на ДАРОВОЙ глубине, где `med` гладка; канал с тех пор сменился дважды (заработанный
диспаритет · перевод на близость границей канала), а запись пережила оба переезда и закрывала
вопрос. У поля производителя ДВА, и второй (`vert`) красит массой ЦЕЛУЮ СТРОКУ. Теперь они
РАЗДЕЛЕНЫ в выводе (⓪bis) — сравнивать их надо ТОЧНОСТЬЮ, а не долей: общий бар режет обоих
одинаково, а болен из них один.

⊙⊙ И РАЗЛИЧИТЕЛЬ, ПОХОЖЕ, НЕ НАДО СТРОИТЬ — ОН УЖЕ ПОСЧИТАН И НЕ ПРОЧИТАН. `_earned_disparity`
умеет `with_conf=True` с 07-30, и продакшен не звал его НИ РАЗУ: поле получало голую карту.
Комментарий у самого вызова называл ровно то, что выбрасывалось, — «знание, ГДЕ он не знает».
Уверенность там не выдумана: у стерео это КОГЕРЕНТНОСТЬ², у плоскости `(y−y₀)²`, у сшивки —
СОГЛАСИЕ двух источников. Это та же форма, что «запас над тождеством» у примитива зрения: где
согласия нет, притязания нет.

⚠⚠ ПРЕ-РЕГИСТРАЦИЯ ИЗ МЕХАНИЗМА, до прогона — иначе любой исход объяснится задним числом.
Читается ⓪ ПЕРЕД ①-⑤; если ⓪ красный, прибор сломан и остальное не читается вовсе.

  ⓪ САМОПРОВЕРКА. (а) Истина в ОБА плеча ⇒ выдумки РОВНО 0.00%: иначе дефект производит сам
    прибор. (б) Истина обязана видеть хоть какую-то массу — иначе «выдумка 100%» тривиальна.
    (в) ⊗ ЭТО ОЖИДАНИЕ УСТАРЕЛО ВМЕСТЕ С КАНАЛОМ, а не орган его нарушил (08-12). Писалось оно,
        когда `_depth_map` нёс ДАРОВУЮ глубину: мир подсказывал зрение на 221 высоту глаза, и
        выдумка честно лежала в дальней половине — там, куда пара не достаёт вовсе. С переводом
        канала на ЗАРАБОТАННУЮ близость предел стал 45.5 высот (`f·b/σ`, из геометрии), и выдумка
        переехала в СЕРЕДИНУ: 9.2% в дальней половине против ожидаемого большинства.
        ⊙ Сверено деревьями до и после правки гейта — 9.2% там и там ⇒ это состояние канала, а не
        след правки. Строка оставлена КРАСНОЙ намеренно: она и должна кричать, пока не переписана
        под честный канал, — но кричит она об ожидании, не о дефекте.
    Не легла ⇒ харнесс НЕ ТОТ, и с прошлым замером эти числа не сравнимы.
  ① РАЗДЕЛЯЕТ ЛИ УВЕРЕННОСТЬ. AUC = доля пар (подтверждённая, выдуманная), где у подтверждённой
    уверенность ВЫШЕ. 0.50 = не разделяет вовсе (гипотеза мертва) · ≥0.70 = разделяет.
  ② РАЗДЕЛЯЕТ ЛИ ДАЛЬНОСТЬ. Тот же AUC, но по `z` строки (ближе = подтверждённая). Вчера сказано
    резать ПО ДАЛЬНОСТИ СТРОКИ ⇒ здесь она соперник уверенности, а не союзник: побеждает та, у
    кого AUC выше. ⚠ Величины СВЯЗАНЫ (у плоскости точность и есть `(y−y₀)²`), поэтому третьим
    печатается AUC уверенности ВНУТРИ полосы дальности — что она добавляет СВЕРХ строки.
  ③ ЦЕНА РЕЗА. Порог, снимающий 80% выдумки, — сколько подтверждённой он забирает. Дороже 20%
    ⇒ различитель есть, но платить за него нечем.
  ④ ЧЕМ ЖИВЁТ ПОТРЕБИТЕЛЬ. Доля выдуманной массы В КОРИДОРЕ (|X| < BODY_HALF) до и после реза —
    тормозит машину именно она, а не средняя по кадру.
  ⑤ ФИЗИЧЕСКИЙ ПРЕДЕЛ. У плоскости `d = b·(y−y₀)/h`; собственный шум фазы измерен (0.48 px в
    верхней десятине по когерентности). Строка, где плановый диспаритет падает НИЖЕ шума, и есть
    «докуда вправе» ИЗ ФИЗИКИ. Совпала с эмпирической границей ⇒ резать можно без подгонки.

⚠ Ни одна из величин ниже НЕ ПОДКЛЮЧЕНА: поле обоих плеч строится СВЕЖИМ экземпляром каждый тик
(держимой картины нет ни у кого ⇒ асимметрии памяти нет), субстрат едет ровно как в ездовом гейте.
Харнесс — ДОСЛОВНО `crash_attribution_probe`/`drive_reference_probe`, иначе политика разойдётся.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/false_mass_probe.py
     FM_FRAMES — кадров на сид (700) · FM_SEEDS — сиды (0,1,2) · FM_TRAFFIC — плотность (0.4)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("FM_FRAMES", 700))
SEEDS = [int(s) for s in os.environ.get("FM_SEEDS", "0,1,2").split(",")]
TRAFFIC = float(os.environ.get("FM_TRAFFIC", 0.4))
PHASE_NOISE_PX = 0.48        # собственный шум фазы, мерено 07-30 (верхняя десятина когерентности)

from utils.determinism import pin  # noqa: E402

pin()


def block_pick(depth, conf, hw):
    """Блок-максимум поля (`video._block_max`), но уверенность берётся У ПОБЕДИВШЕЙ клетки.

    ⊙ Дальность клетки поля — это БЛИЖАЙШАЯ под-клетка блока, значит и уверенность клетки есть
    уверенность ИМЕННО ЕЁ, а не максимум по блоку (тот был бы оптимистичен ровно там, где блок
    и врёт). Самопроверка на месте: карта обязана совпасть с `_block_max` БИТ В БИТ."""
    a = np.asarray(depth, dtype=float)
    c = np.asarray(conf, dtype=float)
    H, W = a.shape[:2]
    th, tw = int(hw[0]), int(hw[1])
    if (H, W) == (th, tw):
        return a, c
    sy, sx = max(1, H // th), max(1, W // tw)
    h, w = th * sy, tw * sx
    ab = a[:h, :w].reshape(th, sy, tw, sx).transpose(0, 2, 1, 3).reshape(th, tw, sy * sx)
    cb = c[:h, :w].reshape(th, sy, tw, sx).transpose(0, 2, 1, 3).reshape(th, tw, sy * sx)
    i = np.argmax(ab, axis=2)[..., None]
    return np.take_along_axis(ab, i, 2)[..., 0], np.take_along_axis(cb, i, 2)[..., 0]


def auc(pos, neg):
    """Доля пар, где `pos` больше `neg` (связи — половиной). Ранговая, шкалы не требует."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    if pos.size > 20000:
        pos = np.random.default_rng(0).choice(pos, 20000, replace=False)
    if neg.size > 20000:
        neg = np.random.default_rng(1).choice(neg, 20000, replace=False)
    al = np.concatenate([pos, neg])
    r = np.empty(al.size, float)
    o = np.argsort(al, kind="stable")
    s = al[o]
    i = 0
    while i < s.size:                                   # средний ранг связям
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def run_one(seed, cells):
    import inspect

    import process.eye_field as EF
    from api.runtime import Runtime
    from process.affordance_field import ground_domain as _gd
    from process.metadrive_world import MetaDriveWorld
    from process.video import PHASE_NOISE_PX, _block_max, _on_grid

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=True, seed=seed, traffic=TRAFFIC)
    steer = throttle = 0.0
    selfchk = {"same": 0, "tru_mass": 0, "ticks": 0}
    try:
        for i in range(FRAMES):
            world.step(0.06, steer=steer, throttle=throttle)
            frame = world.render()
            # ⚠⚠ ИСТИНУ СНИМАТЬ ДО ПРАВОГО ГЛАЗА. `render(eye_shift=…)` перезаписывает `world.depth`
            # глубиной ПРАВОГО глаза, и судья начинал сверять левую карту с правой истиной.
            # (тот же дефект живёт в `crash_attribution_probe`, там он даёт сдвиг 0.064 м).
            depth_true = np.asarray(world.depth, dtype=float).copy()
            crashed, cspeed, kinds = world.take_hits()
            thin = (i % 3 != 0)
            # ⚠ ДОСЛОВНО контракт ездового гейта
            kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                      depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                      crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                      g_lon=float(getattr(world, "g_lon", 0.0)),
                      offroad=bool(getattr(world, "offroad", False)),
                      skip_recall=True, dt=0.06, thin=thin)
            if not thin:
                # ⊗⊗ ЗДЕСЬ СТОЯЛ `render(eye_shift=0.064)` — ПОСЛЕДНИЙ В ДЕРЕВЕ старый путь, при
                # том что докстринг выше обещает харнесс ДОСЛОВНО как у `crash_attribution_probe`,
                # а тот на `render_right()` с 08-12. Перевод оплачен ЗАМЕРОМ, а не рассуждением:
                # оба глаза дают одну картинку (расходится ~1 пиксель из 590 000), `_earned_disparity`
                # совпадает до 4-го знака, а поза тела между кадрами пары не меняется вовсе
                # (Δ 0.000000) — заём камеры шагает `taskMgr`, но не физикой. ⇒ вердикт не движется,
                # уходят только цена (три сенсора и ~180 мс против 2.1) и капкан: старый путь
                # ПИШЕТ `world.depth` правым глазом, и любая будущая правка порядка строк здесь
                # молча увозила бы истину на базу.
                kw["frame_right"] = world.render_right()
            tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
            m = tr.get("motor") or {}
            steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
            if thin:
                continue
            vs = getattr(rt, "_video_stream", None)
            f_sub = getattr(vs, "_last_field", None)
            dm = getattr(vs, "_depth_map", None)
            dc = getattr(vs, "_depth_conf", None)
            if f_sub is None or f_sub.state is None or dm is None or dc is None:
                continue
            fs = (int(f_sub.y0) + int(f_sub.state.shape[0]), int(f_sub.state.shape[1]))
            d_s, c_s = block_pick(dm, dc, fs)
            assert np.array_equal(d_s, _block_max(np.asarray(dm, dtype=float), fs)), \
                "block_pick разошёлся с `_block_max` — прибор не воспроизводит поле"
            d_t = _block_max(depth_true, fs)
            law, sf, dt = world.depth_law(), float(f_sub._sf), float(f_sub._dt_s)
            # ⊙ ПРИТЯЗАНИЕ БЕРЁТСЯ У ПРОДАКШЕНА, а не переписывается здесь: иначе проба и тик
            # разойдутся, и разницу спишут на предмет (правило дня 08-07).
            _dv, _dc = _on_grid(dm, dc, fs)
            assert np.array_equal(np.asarray(_dv, dtype=float), d_s), "`_on_grid` ≠ `block_pick`"
            # ⊗⊗⊗⊗ БАР СРАВНИВАЕТСЯ С ВЕЛИЧИНОЙ ПОТРЕБИТЕЛЯ. Первая редакция сравнивала заявленную
            # ошибку `σ₀/c` с АБСОЛЮТНЫМ диспаритетом, а гейт массы живёт ИЗБЫТКОМ над медианой
            # строки. Заявление должно сопоставляться с тем, О ЧЁМ ОНО ⇒ `c·excess ≥ σ₀`, и на
            # честной паре 64 мм это решает: у стереопары `|d|` падает как `1/Z`, поэтому бар на
            # нём есть ЗАЯВЛЕНИЕ ПРЕДЕЛА ДАЛЬНОСТИ (снято выдумки в коридоре 76.2% против 99.6%).
            exc_f = np.zeros(fs)
            _y0f, _lw, _exc, _gt, _md = _gd(d_s)
            exc_f[_y0f:] = _exc
            a = EF.EyeField().build(d_s, speed_frac=sf, law=law, dt_s=dt)   # свежий: без держимой
            a1 = EF.EyeField().build(d_s, speed_frac=sf, law=law, dt_s=dt,  # ПРОДАКШЕН
                                     conf=c_s, noise_px=PHASE_NOISE_PX)
            b = EF.EyeField().build(d_t, speed_frac=sf, law=law, dt_s=dt)
            if a.state is None or b.state is None or a.state.shape != b.state.shape:
                continue
            r0, (nr, w) = int(a.y0), a.state.shape
            conf = c_s[r0:r0 + nr, :]
            z = (a._fpx / a._dy[:, 0])[:, None] * np.ones((1, w))
            X = np.abs((np.arange(w, dtype=float) - (w - 1) / 2.0)[None, :] / a._dy)
            # ⊙⊙ ОТНОСИТЕЛЬНЫЙ ИЗБЫТОК — четвёртая величина, и она из механизма. Гейт массы
            # АБСОЛЮТЕН (`excess.mean() + K·std` в пикселях диспаритета), а ошибка канала
            # ОТНОСИТЕЛЬНА: у близкой строки диспаритет 20 px, и 8% ошибки уже перешагивают гейт,
            # тогда как у дальней те же 8% — сотые доли. Если выдумка живёт в БЛИЖНЕЙ зоне,
            # различитель обязан быть отношением, а не порогом (08-06: «всё, что отношение,
            # работало; всё, что абсолютная шкала, — нет»).
            y0g, lower, excess, gate, med = _gd(d_s)
            rel = np.zeros((nr, w))
            _lo, _hi = max(r0, y0g), fs[0]
            if _hi > _lo:
                rel[_lo - r0:_hi - r0] = (excess / np.maximum(med[:, None], 1e-6))[_lo - y0g:_hi - y0g]
            aex = exc_f[r0:r0 + nr, :]                    # избыток АБСОЛЮТНЫЙ, в px диспаритета
            # ⊗⊗⊗⊗ КТО РОДИЛ КЛЕТКУ. У поля ПРОИЗВОДИТЕЛЯ ДВА (`eye_field:161`):
            #     st = where(mass | vert[:, None], 2, 1)
            # поклеточный избыток — и `vert`, красящий массой ЦЕЛУЮ СТРОКУ. Прибор их не различал,
            # и запись «ложная масса рождена на 100% гейтом `mass`» (докстринг выше) держалась с
            # 08-07 — с ДАРОВОЙ глубины, где `med` гладка и ход строки не проваливается. Канал с
            # тех пор сменился дважды, а запись пережила оба переезда.
            # ⊗⊗⊗⊗ МАСКА СТЕН БЕРЁТСЯ У САМОГО ПОЛЯ, А НЕ ВОСПРОИЗВОДИТСЯ ЗДЕСЬ. Первая редакция
            # копировала правило «дословно из `eye_field`» — и в тот же час, когда правило
            # сменилось, копия разошлась молча: проба считала строки СТАРЫМ правилом и метила
            # числа чужим именем. Ровно класс `defaulted_probe` (08-12): копия есть единственный
            # способ разойтись без единого сообщения об ошибке.
            _vrow = getattr(a, "_vert_rows", None)
            assert _vrow is not None, "поле не опубликовало маску стен — прибору нечего спрашивать"
            _vy0, _vr = _vrow
            assert _vy0 == y0g and len(_vr) == len(med), "маска стен снята не с той области земли"
            born_m = np.zeros((nr, w), bool)
            born_v = np.zeros((nr, w), bool)
            if _hi > _lo:
                _s2 = slice(_lo - r0, _hi - r0)
                born_m[_s2] = (excess > gate)[_lo - y0g:_hi - y0g]
                born_v[_s2] = _vr[_lo - y0g:_hi - y0g, None]
            sub2, tru2, tru1 = a.state == 2, b.state == 2, b.state == 1
            for key, sel in (("fake", sub2 & tru1), ("real", sub2 & tru2)):
                cells[key].append(np.stack([conf[sel], z[sel], X[sel], rel[sel],
                                            conf[sel] * np.abs(d_s[r0:r0 + nr, :][sel]),
                                            conf[sel] * aex[sel],
                                            born_m[sel].astype(float),
                                            born_v[sel].astype(float)]))
            # ⊙ ТО ЖЕ РАСЩЕПЛЕНИЕ У ПРОДАКШЕНА: притязание режет клетки, а не строки, и вопрос
            # «кого именно оно достаёт» имеет смысл только по производителю.
            _p2 = a1.state == 2
            cells["born"].append((int((sub2 & tru1 & born_m & ~born_v).sum()),
                                  int((sub2 & tru1 & born_v & ~born_m).sum()),
                                  int((sub2 & tru1 & born_v & born_m).sum()),
                                  int((sub2 & tru2 & born_m & ~born_v).sum()),
                                  int((sub2 & tru2 & born_v & ~born_m).sum()),
                                  int((sub2 & tru2 & born_v & born_m).sum()),
                                  int((_p2 & tru1 & born_v & ~born_m).sum()),
                                  int((_p2 & tru1 & born_m).sum()),
                                  int(_vr.sum()), int(len(_vr))))
            cells["miss"].append(int((~sub2 & tru2).sum()))
            cells["unjudged"].append(int((sub2 & (b.state == 0)).sum()))
            cells["z_span"].append((float(z.min()), float(z.max())))
            # ⊕ ИСХОД ОБОИХ ПРАВИЛ, тем же судьёй и в том же прогоне
            corr = X < a.body_half        # ⊙ у ПОЛЯ, не у модуля: тело переводится высотой глаза
            cells["body_half"].append(float(a.body_half))
            for key, fld in (("after", a1),):
                s1 = fld.state == 2
                cells[key].append((int((s1 & tru1).sum()), int((s1 & tru2).sum()),
                                   int((~s1 & tru2).sum()), int((s1 & tru1 & corr).sum()),
                                   int((s1 & tru2 & corr).sum()),
                                   int((sub2 & tru1 & corr).sum()), int((sub2 & tru2 & corr).sum()),
                                   float((fld.state == 0).mean()), float((a.state == 0).mean())))
            s1 = a1.state == 2
            # ⊙ КОГО ИМЕННО СНЯЛО ПРИТЯЗАНИЕ — по дальности: правка обязана оказаться ЗАЯВЛЕНИЕМ
            # ПРЕДЕЛА, а не общим ослаблением. Снятое вдали законно (база 6.4 см там слепа),
            # снятое вблизи было бы потерей зрения.
            lost = (sub2 & ~s1)
            cells["lost_z"].append(np.stack([z[lost], tru2[lost].astype(float)]))
            if selfchk["ticks"] == 0:            # ⓪(а) истина в ОБА плеча — раз на сид, больше незачем
                c2 = EF.EyeField().build(d_t, speed_frac=sf, law=law, dt_s=dt)
                selfchk["same"] += int(((c2.state == 2) & (b.state == 1)).sum())
            selfchk["tru_mass"] += int(tru2.sum())
            selfchk["ticks"] += 1
    finally:
        world.close()
    return selfchk


def main():
    print(f"кадров {FRAMES} · сиды {SEEDS} · трафик {TRAFFIC} · глубина ЗАРАБОТАННАЯ\n")
    cells = {k: [] for k in ("fake", "real", "miss", "unjudged", "z_span", "after", "lost_z",
                             "born", "body_half")}
    tot = {"same": 0, "tru_mass": 0, "ticks": 0}
    for s in SEEDS:
        sc = run_one(s, cells)
        for k in tot:
            tot[k] += sc[k]
        print(f"  сид {s}: тиков {sc['ticks']}")
    if not cells["fake"] or not cells["real"]:
        print("\n  ⊗ одна из корзин пуста — судить нечем.")
        return 1
    fake = np.concatenate(cells["fake"], axis=1)
    real = np.concatenate(cells["real"], axis=1)
    n_f, n_r = fake.shape[1], real.shape[1]
    zlo = min(a for a, _ in cells["z_span"]); zhi = max(b for _, b in cells["z_span"])

    print("\n⓪ САМОПРОВЕРКА")
    print(f"   (а) истина в оба плеча — выдумки {tot['same']}   "
          f"{'✅ 0' if tot['same'] == 0 else '⊗ ПРИБОР ПРОИЗВОДИТ ДЕФЕКТ'}")
    print(f"   (б) истина видит массы, клеток          {tot['tru_mass']:>9}   "
          f"{'✅' if tot['tru_mass'] > 1000 else '⊗ мир пуст — выдумка тривиальна'}")
    zmid = 0.5 * (zlo + zhi)
    far = float((fake[1] > zmid).mean())
    print(f"   (в) выдумка в ДАЛЬНЕЙ половине области  {far:>9.1%}   "
          f"{'✅ вчерашнее воспроизведено' if far > 0.6 else '⊗ ВЫДУМКА НЕ ТАМ, ГДЕ ЗАПИСАНО'}")

    print(f"\n   масса субстрата: выдуманная {n_f} · подтверждённая {n_r} "
          f"({n_f / max(n_f + n_r, 1):.1%} выдумки) · пропусков {sum(cells['miss'])} "
          f"· истина не судит {sum(cells['unjudged'])}")

    if cells["born"]:
        B = np.array(cells["born"], float).sum(0)
        fm, fv, fb, rm, rv, rb, pv, pm, vrows, rows = B
        print("\n⓪bis КТО РОДИЛ МАССУ — избыток поклеточно против `vert` на ЦЕЛУЮ СТРОКУ")
        print(f"   {'производитель':>16}{'выдуманных':>12}{'подтв':>9}{'точность':>11}"
              f"{'доля выдумки':>14}")
        for nm, f_, r_ in (("избыток", fm, rm), ("vert", fv, rv), ("оба", fb, rb)):
            print(f"   {nm:>16}{int(f_):>12}{int(r_):>9}{r_ / max(f_ + r_, 1):>11.1%}"
                  f"{f_ / max(n_f, 1):>13.1%}")
        print(f"   строк объявлено ВЕРТИКАЛЬЮ {int(vrows)} из {int(rows)} "
              f"({vrows / max(rows, 1):.1%}) — и каждая красит массой ВСЮ ширину")
        print(f"   ⇒ после притязания выдумки от `vert` остаётся {int(pv)}, от избытка {int(pm)}")
        print("   ⊙ производитель, чья точность заметно НИЖЕ соседа, и есть адрес правки:")
        print("     общий бар одинаково режет обоих, а болен из них один")

    print(f"\n   ПРОФИЛЬ ПО ДАЛЬНОСТИ\n   {'полоса, высот':>16}{'выдуманных':>12}"
          f"{'подтв':>8}{'доля выдумки':>14}{'мед conf':>10}{'мед отн.изб':>12}")
    for k, (a_, b_) in enumerate([(0, 3), (3, 6), (6, 10), (10, 20), (20, 1e9)]):
        mf = (fake[1] >= a_) & (fake[1] < b_)
        mr = (real[1] >= a_) & (real[1] < b_)
        nf, nr_ = int(mf.sum()), int(mr.sum())
        hi = "∞" if b_ > 1e8 else f"{b_:g}"
        print(f"   {a_:>7g}…{hi:<8}{nf:>12}{nr_:>8}{nf / max(nf + nr_, 1):>13.1%}"
              f"{np.median(fake[0][mf]) if nf else float('nan'):>10.3f}"
              f"{np.median(fake[3][mf]) if nf else float('nan'):>12.3f}")

    print(f"\n   ТРИ СОПЕРНИКА — кто отделяет выдуманную массу от подтверждённой (AUC, 0.50 = никак)")
    contest = (("① уверенность канала", real[0], fake[0], +1),
               ("② близость (−z)     ", -real[1], -fake[1], -1),
               ("③ ОТНОСИТЕЛЬНЫЙ избыток", real[3], fake[3], +1),
               ("④ бар c·|d| (нынешний)", real[4], fake[4], +1),
               ("⑤ бар c·ИЗБЫТОК", real[5], fake[5], +1))
    aucs = {}
    for name, rv, fv, _s in contest:
        aucs[name] = auc(rv, fv)
        print(f"   {name:<24} AUC {aucs[name]:>6.3f}   "
              f"мед подтв {np.median(rv):>8.3f} против выдум {np.median(fv):>8.3f}")
    # что уверенность добавляет СВЕРХ строки — внутри узких полос дальности
    edges = np.quantile(np.concatenate([real[1], fake[1]]), np.linspace(0, 1, 6))
    wc, wr = [], []
    for k in range(5):
        mr = (real[1] >= edges[k]) & (real[1] <= edges[k + 1])
        mf = (fake[1] >= edges[k]) & (fake[1] <= edges[k + 1])
        if mr.sum() > 50 and mf.sum() > 50:
            wc.append(auc(real[0][mr], fake[0][mf]))
            wr.append(auc(real[3][mr], fake[3][mf]))
    if wc:
        print(f"   ⊙ ВНУТРИ полосы дальности: уверенность {np.mean(wc):.3f} · "
              f"отн.избыток {np.mean(wr):.3f}  — что добавляется СВЕРХ строки")

    print("\n④ ЦЕНА РЕЗА (снять 80% выдумки)")
    for name, rv, fv, sgn in contest:
        thr = np.quantile(fv, 0.80)
        lost = float((rv <= thr).mean())
        print(f"   по {name:<24} порог {sgn * thr:>8.3f}   теряется подтверждённой {lost:>6.1%}   "
              f"{'✅' if lost < 0.20 else '⊗ дорого'}")

    # ⊙ ПОЛУШИРИНА ТЕЛА БЕРЁТСЯ У ПОЛЯ ТОГО ЖЕ ПРОГОНА, а не у модуля: тело объявлено в МЕТРАХ и
    # переводится в единицу поля ОБЪЯВЛЕННОЙ высотой глаза (08-13). Модульная копия верна только
    # при посадке 1.5 м и разошлась бы молча на любой другой.
    _bh = float(np.median(cells["body_half"])) if cells["body_half"] else 0.6
    print(f"\n⑤ КОРИДОР (|X| < {_bh:.3f} высот глаза) — им и тормозит")
    cf, cr = fake[2] < _bh, real[2] < _bh
    print(f"   выдуманной массы в коридоре {int(cf.sum())} против подтверждённой {int(cr.sum())}"
          f"   ⇒ выдумка {cf.sum() / max(cf.sum() + cr.sum(), 1):.1%} того, что видит поле")
    for name, rv, fv, _s in contest:
        thr = np.quantile(fv, 0.80)
        print(f"   после реза по {name:<24} в коридоре остаётся выдумки "
              f"{int((fv[cf] > thr).sum()):>7} · подтверждённой {int((rv[cr] > thr).sum()):>7}")

    if cells["after"]:
        print("\n⑥ ИСХОД ДВУХ ПРАВИЛ — тот же судья, тот же прогон")
        print(f"   {'':<26}{'выдуманной':>12}{'подтв':>9}{'пропусков':>11}{'«не знаю»':>12}")
        A0 = np.array(cells["after"], float)
        print(f"   {'БЕЗ притязания':<26}{n_f:>12}{n_r:>9}{sum(cells['miss']):>11}"
              f"{A0[:, 8].mean():>11.1%}")
        for key, lbl in (("after", "c·ИЗБЫТОК ≥ σ₀ (в тике)"),):
            A = np.array(cells[key], float)
            f1, r1, m1, cf1, cr1, cf0, cr0, u1, _u0 = A.sum(0)
            print(f"   {lbl:<26}{int(f1):>12}{int(r1):>9}{int(m1):>11}"
                  f"{A[:, 7].mean():>11.1%}")
            print(f"   {'':<26}⇒ выдумки снято {1 - f1 / max(n_f, 1):>6.1%} · подтверждённой "
                  f"сохранено {r1 / max(n_r, 1):>6.1%} · в КОРИДОРЕ снято "
                  f"{1 - cf1 / max(cf0, 1):>6.1%} (подтв {int(cr0)} → {int(cr1)})")
        if cells["lost_z"]:
            L = np.concatenate(cells["lost_z"], axis=1)
            print(f"\n   ЧТО СНЯТО — по дальности (правка обязана быть ЗАЯВЛЕНИЕМ ПРЕДЕЛА):")
            print(f"   {'полоса, высот':>16}{'снято клеток':>14}{'из них подтв':>14}")
            for a_, b_ in [(0, 3), (3, 6), (6, 10), (10, 20), (20, 1e9)]:
                mk = (L[0] >= a_) & (L[0] < b_)
                hi = "∞" if b_ > 1e8 else f"{b_:g}"
                print(f"   {a_:>7g}…{hi:<8}{int(mk.sum()):>14}{int(L[1][mk].sum()):>14}")

    print("\n⑦ ФИЗИЧЕСКИЙ ПРЕДЕЛ канала — «докуда вправе» ИЗ ГЕОМЕТРИИ, без единой подгонки")
    from adapters.phase_visual import baseline, eye_h, focal_px
    # плоскость: d = b·dy/h, а дальность z = f/dy ⇒ d = b·f/(h·z). Предел там, где d = шум фазы.
    z_lim = float(baseline()) * float(focal_px()) / (max(float(eye_h()), 1e-6) * PHASE_NOISE_PX)
    print(f"   область земли {zlo:.1f}…{zhi:.1f} высот глаза · база {baseline():.3f} м · "
          f"высота глаза {eye_h():.3f} м · фокус {focal_px():.1f} px")
    print(f"   предел из физики   {z_lim:>6.1f} высот  (диспаритет плоскости падает до {PHASE_NOISE_PX} px)")
    print(f"   медиана выдумки    {np.median(fake[1]):>6.1f} высот   "
          f"· медиана подтверждённой {np.median(real[1]):>6.1f}")
    print(f"   доля выдумки ДАЛЬШЕ предела {float((fake[1] > z_lim).mean()):>6.1%}   "
          f"· доля подтверждённой дальше {float((real[1] > z_lim).mean()):>6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
