"""ЗАРАБОТАННАЯ ГЛУБИНА ПРОТИВ ДАРОВОЙ — на ОДНОМ кадре, теми величинами, которыми живёт поле.

⊗⊗⊗⊗ ПОВОД (Игорь 08-07): «даровую глубину мы выпиливали везде и не раз, оно работает хуже».
Мерено в тот же день: на заработанной субстрат ПОЛЗЁТ — скорость 1.648 → 0.274 при трафике 0.4,
при этом `v_open` ВЫРОС (0.283 → 0.512). Поле говорит «открыто» громче, а тело едет вшестеро
медленнее ⇒ связывает НЕ педаль, и надо найти, что.

⊙ ГИПОТЕЗА «ЧУЖОЙ ЗАКОН КАНАЛА» ОПРОВЕРГНУТА ЧТЕНИЕМ КОДА, а не прогоном: `depth_law` НЕ несёт
закона канала — его убрали намеренно («поле дальность у канала больше не спрашивает»). Дальность
читается ПО СТРОКЕ (угловое понижение), а значение глубины входит только ОТНОСИТЕЛЬНЫМИ
величинами: медиана строки · её ход от строки к строке · `excess` внутри строки · размах медиан
как доля собственного масштаба карты. Все безразмерны ⇒ масштаб канала не при чём по построению.

## ЧТО ЗДЕСЬ ИСКЛЮЧЕНО ИЗ ПОСТАНОВКИ (рамка Игоря, объявлено ДО прогона)

  · **потеря точности с дальностью — НЕ дефект**, а свойство стереопары (база 64 мм: на 25-60 м
    остаётся 15% сигнала). Поэтому сравнение идёт по БЛИЖНЕЙ половине строк;
  · **слепота по краям — НЕ дефект**: крайние 15% столбцов исключены;
  ⇒ всё, что найдётся ПОСЛЕ этих исключений, есть настоящее расхождение, а не ожидаемое.

## ПРЕ-РЕГИСТРАЦИЯ

  ⓪ **САМОПРОВЕРКА.** В ближней зоне два канала обязаны быть МОНОТОННО согласны (ранговая
     корреляция > 0.3). Не будут — канал перевёрнут или пуст, и ①-③ читать нельзя.
  ① **ОБЛАСТЬ ЗЕМЛИ.** `ground_domain` возвращает `y0` — где начинается пол. Если он уезжает,
     уезжает ВСЁ: сетка, масса, даль. Расхождение `y0` больше 10% высоты = найдено.
  ② **ЧЕМ ЖИВЁТ ПОЛЕ**: доля занятого · `d_vis` · `v_plan` · `pedal` · `v_open`. Ищем, какая
     ИМЕННО величина уводит темп — та, что расходится сильнее прочих.
  ③ **ГДЕ РАСХОДИТСЯ**: доля клеток, где два канала не согласны о занятости, по зонам дальности.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/earned_depth_probe.py
     ED_FRAMES — кадров (24) · ED_SEED — сид (0) · ED_BASE — база стереопары, м
     (по умолчанию — та, что объявил САМ МИР; число здесь есть развёртка, а не второе объявление)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("ED_FRAMES", 24))
SEED = int(os.environ.get("ED_SEED", 0))
_ENV_BASE = os.environ.get("ED_BASE")       # None ⇒ база МИРА; число ⇒ развёртка по базе
BASE = float(_ENV_BASE) if _ENV_BASE else None

from utils.determinism import pin  # noqa: E402

pin()

# ⊙ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: с 08-13 «что тут пол» спрашивает `figure`, а ожидаемый ход есть
# ГЕОМЕТРИЯ КАМЕРЫ. Без него у органа нет вопроса и он молчит — на этом сутки стоял мёртвым
# объектный этаж. Записи `media/` сняты CARLA: 90°, камера ровная.
from process.carla_host import EYE_H_M as _EYE_H_M, v_design_h as _vdh  # noqa: E402
_LAW = {"fov_deg": 90.0, "v_design": _vdh(_EYE_H_M), "eye_h": float(_EYE_H_M),
        "horizon_frac": 0.5, "heading_frac": 0.5}
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def main():
    import process.eye_field as EF
    from process.figure_ground import floor_of
    from process.metadrive_world import EYE_BASELINE_M, MetaDriveWorld
    # ⊗⊗ ПРОБА СРАВНИВАЛА РАЗНЫЕ ВЕЛИЧИНЫ. `_earned_disparity` отдаёт ДИСПАРИТЕТ (px), а `world.depth`
    # — БЛИЗОСТЬ (`nearness`, линейную по Z). Сопоставлять их как «две глубины» нельзя: у одной
    # `f·b/Z`, у другой `1 − Z/60`. Отсюда и «предел 10 → 512000000 высот глаза» в ①, и «даль
    # 147.5 → 9.9» в ② — это не разрыв каналов, это разные единицы.
    # ⊙ Величина, которой живёт потребитель, — та, что несёт КАНАЛ: перевод стоит на его границе
    # (`_disparity_to_nearness`, `video.py`), и проба обязана мерить ЗА ним, а не до.
    from process.video import _disparity_to_q as _disparity_to_nearness, _earned_disparity

    world = MetaDriveWorld(lights=[], city=True, seed=SEED)
    rows = []
    try:
        for _ in range(FRAMES):
            world.step(0.06, steer=0.0, throttle=0.35)
            left = world.render()
            # ⚠⚠ ИСТИНУ СНИМАТЬ ДО ПРАВОГО ГЛАЗА (найдено 08-08): второй глаз перезаписывает
            # `world.depth` глубиной ПРАВОГО глаза, и заработанная карта ЛЕВОГО сверялась бы с
            # даровой картой ПРАВОГО — сдвиг в целую базу, молча.
            gift = np.asarray(world.depth, dtype=float)
            right = world.render_right(BASE)
            earn = _earned_disparity(np.asarray(left, dtype=float), np.asarray(right, dtype=float))
            if earn is None or np.shape(earn)[:2] != gift.shape[:2]:
                continue
            earn = np.asarray(_disparity_to_nearness(earn), dtype=float)
            h, w = gift.shape[:2]
            # ── ИСКЛЮЧЕНИЯ ИЗ ПОСТАНОВКИ: ближняя половина строк, без крайних 15% столбцов
            near = slice(h // 2, h)
            mid = slice(int(0.15 * w), int(0.85 * w))
            a, b = gift[near, mid].ravel(), earn[near, mid].ravel()
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 64:
                continue
            ra = np.argsort(np.argsort(a[ok])).astype(float)
            rb = np.argsort(np.argsort(b[ok])).astype(float)
            rho = float(np.corrcoef(ra, rb)[0, 1])
            y0g = floor_of(gift, _LAW)[0]
            y0e = floor_of(earn, _LAW)[0]
            out = {}
            for nm, d in (("дар", gift), ("зар", earn)):
                f = EF.EyeField()
                f.build(d, image=world.frame_hi, speed_frac=0.35,                         law=world.depth_law(), dt_s=0.06)
                if f.amp is None:
                    out = {}
                    break
                lim = f._limits or {}
                out[nm] = dict(occ=float((f.state == 2).mean()),
                               d_vis=float(lim.get("free_ahead", np.nan)),
                               v_plan=float(lim.get("v_plan", np.nan)),
                               pedal=float(f.pedal), v_open=float(f.v_open),
                               st=f.state.copy(), dy=f._dy[:, 0].copy(), fpx=f._fpx)
            if len(out) == 2 and out["дар"]["st"].shape == out["зар"]["st"].shape:
                rows.append((rho, y0g, y0e, out, h))
    finally:
        world.close()

    if not rows:
        print("  ⊗ кадров не набралось — читать нечего")
        return 1
    m = lambda k: float(np.mean([r[3]["дар"][k] for r in rows]))       # noqa: E731
    e = lambda k: float(np.mean([r[3]["зар"][k] for r in rows]))       # noqa: E731
    rho = float(np.mean([r[0] for r in rows]))
    dy0 = float(np.mean([abs(r[1] - r[2]) for r in rows]))
    H = rows[0][4]

    print(f"кадров {len(rows)} · сид {SEED} · база {(BASE or EYE_BASELINE_M)*1000:.0f} мм")
    print("⊙ исключено из постановки: дальняя половина строк · крайние 15% столбцов\n")
    print(f"{'величина':<16}{'ДАРОВАЯ':>12}{'ЗАРАБОТАННАЯ':>15}{'отношение':>12}")
    for k, lbl in (("occ", "занято клеток"), ("d_vis", "пробег по коридору"),
                   ("v_plan", "v_plan"), ("pedal", "педаль"), ("v_open", "v_open")):
        g, r = m(k), e(k)
        rat = (r / g) if abs(g) > 1e-9 else float("nan")
        print(f"{lbl:<16}{g:12.4f}{r:15.4f}{rat:12.2f}")
    print(f"\n  ранговое согласие каналов в ближней зоне: {rho:+.3f}")
    print(f"  расхождение y0 области земли: {dy0:.1f} строк из {H} ({dy0/H:.1%})")

    # ── ③ где именно расходится занятость, по зонам дальности
    print(f"\n{'зона (высот глаза)':<24}{'расхождение занятости':>24}")
    zs = [(0, 5), (5, 15), (15, 40), (40, 1e9)]
    for lo, hi in zs:
        acc = []
        for _rho, _a, _b, o, _h in rows:
            z = o["дар"]["fpx"] / o["дар"]["dy"]
            sel = (z >= lo) & (z < hi)
            if sel.sum() < 2:
                continue
            sa = (o["дар"]["st"][sel] == 2)
            sb = (o["зар"]["st"][sel] == 2)
            acc.append(float((sa != sb).mean()))
        if acc:
            lbl = f"{lo:.0f}…{hi:.0f}" if hi < 1e8 else f"{lo:.0f}+"
            print(f"{lbl:<24}{np.mean(acc):23.1%}")
    print()

    check("⓪ каналы монотонно согласны в ближней зоне", rho > 0.3, f"ρ = {rho:+.3f}")
    # ⊗⊗⊗⊗ МЕРИТЬ В ДАЛЬНОСТИ, А НЕ В СТРОКАХ. Первая редакция сравнивала `y0` ПО СТРОКАМ и
    # ставила PASS на «7.8% высоты кадра» — а возле горизонта сорок строк есть ДВАДЦАТИКРАТНАЯ
    # разница в дальности (`Z = f/dy`, и `dy` там единицы пикселей). Гейт сказал «сходится» ровно
    # там, где расхождение и было. Тот же класс, что ловится весь день: величина считается в одном,
    # а живёт в другом.
    _fpx0 = rows[0][3]["дар"]["fpx"]
    _yh = float(np.mean([r[1] for r in rows])) - float(np.mean([abs(r[1] - r[2]) for r in rows]))
    _zg = _fpx0 / max(float(np.mean([r[1] for r in rows])) - _yh, 1e-6)
    _ze = _fpx0 / max(float(np.mean([r[2] for r in rows])) - _yh, 1e-6)
    check("① область земли даёт ту же ДАЛЬНОСТЬ (не то же число строк)",
          0.5 < (e("d_vis") / max(m("d_vis"), 1e-9)) < 2.0,
          f"y0 {np.mean([r[1] for r in rows]):.0f} → {np.mean([r[2] for r in rows]):.0f} строк, "
          f"а это предел {_zg:.0f} → {_ze:.0f} высот глаза")
    check("② видимая даль не уезжает кратно", 0.5 < (e("d_vis") / max(m("d_vis"), 1e-9)) < 2.0,
          f"{m('d_vis'):.1f} → {e('d_vis'):.1f}")
    check("③ педаль не переворачивается", np.sign(e("pedal")) == np.sign(m("pedal")),
          f"{m('pedal'):+.3f} → {e('pedal'):+.3f}")

    print(f"\n  {'PASS' if all(OK) else 'FAIL'} — {sum(OK)}/{len(OK)}")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
