"""confidence_scale_probe — МОЖНО ЛИ ИМИ ВЗВЕШИВАТЬ. Четыре уверенности, три необходимых условия.

⊙ ПОВОД. Перепись 08-10 (`docs/action-loop.ru.md` §9quater) показала, что четыре имени —
`coherence` · `_depth_conf` · `_flow_agree` · `_place_agree` — суть ОДНА операция: когерентность
разности фаз (`coherence` — её вырожденный случай, вторая сторона покоится). Все четыре
БЕЗРАЗМЕРНЫ по построению, и отсюда был сделан вывод: значит они могут взвешивать друг друга —
ровно то, ради чего примитив затевался.

⚠⚠ ВЫВОД СДЕЛАН ИЗ ФОРМУЛЫ, А НЕ ИЗ ЗАМЕРА, и это ровно тот род ошибки, на котором проект горел:
безразмерность даёт ПРАВО сравнивать, а не СПОСОБНОСТЬ. Величина может быть безразмерной и при этом
(а) не двигаться, (б) не встречаться с соседкой в одном кадре, (в) не иметь отношения к собственной
ошибке. Любого из трёх довольно, чтобы «взвешивать друг друга» осталось словами.

## ТРИ НЕОБХОДИМЫХ УСЛОВИЯ — пре-регистрация, как читать прогон

  ① ДВИЖЕТСЯ ЛИ. Вес, который не меняется, есть множитель, а множитель в сравнении сокращается
    (это уже мерено на усталости узлов: однородные 0.5 не дали ничего). Бар: собственный разброс
    против собственного уровня — та же идиома, которой сняли `escape_dir`.
  ② СО-ПРИСУТСТВУЮТ ЛИ. Взвешивать можно только то, что доступно ОДНОВРЕМЕННО. Если две живут в
    непересекающихся кадрах, вопрос закрыт до всякой физики.
  ③ ТРЕКАЕТ ЛИ КАЖДАЯ СВОЮ ОШИБКУ. Это и есть определение уверенности: выше уверенность — ближе
    к истине. Не трекает — значит это не уверенность, а просто число, и взвешивать им нельзя.

⚠ ЧЕСТНАЯ ГРАНИЦА ③: истина есть только у ТЕМПА (`world.speed`). У глубины сравнение потребовало бы
поэлементной истины в ДИСПАРИТЕТЕ (метры мира — другая величина, и `1/d` переворачивает зависимости);
у места истины нет вовсе. ⇒ ③ отвечается для `_flow_agree` и НЕ отвечается для прочих — так и
печатается. Прибор, делающий вид, что ответил на всё, хуже прибора, который назвал свой предел.

⊙ И ЭТО РЕШАЮЩАЯ ПРОБА, а не описательная: если `_flow_agree` не трекает ошибку темпа, то замысел
«уверенности взвешивают друг друга» опровергнут на своём же лучшем кандидате — единственном, у
которого есть и потребитель, и истина.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/confidence_scale_probe.py
     CS_FRAMES (300) · CS_SEEDS (0,1) · CS_CITY=0 — кольцо
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("CS_FRAMES", 300))
SEEDS = [int(s) for s in os.environ.get("CS_SEEDS", "0,1").split(",")]
CITY = os.environ.get("CS_CITY", "1") == "1"

from utils.determinism import pin  # noqa: E402

pin()


def run_one(seed: int):
    import inspect
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=CITY, seed=seed,
                           traffic=float(os.environ.get("CS_TRAFFIC", 0.4)))
    rows = []
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        _thin = (i % 3 != 0)
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()))
        if not _thin:
            kw["frame_right"] = world.render_right()
        kw.update(depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  offroad=bool(getattr(world, "offroad", False)),
                  skip_recall=True, dt=0.06, thin=_thin)
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        vs = getattr(rt, "_video_stream", None)
        if vs is None or _thin:
            continue
        # ⚠ БЕЗ `getattr(..., число)`: отсутствие обязано читаться как ОТСУТСТВИЕ (nan), а не как
        # правдоподобное значение — иначе прибор мерит умолчание и не знает об этом (класс E).
        def _f(obj, name):
            v = getattr(obj, name, None)
            try:
                return float(v) if v is not None else np.nan
            except (TypeError, ValueError):
                return np.nan
        def _co(_rt):
            cr = getattr(getattr(_rt, "substrate", None), "cortical_resonator", None)
            return float(cr.coherence()) if cr is not None else np.nan
        dc = getattr(vs, "_depth_conf", None)
        rows.append((
            _f(vs, "_flow_agree"),
            float(np.nanmean(np.asarray(dc, dtype=float))) if dc is not None else np.nan,
            _f(rt, "_place_agree"),
            # ⊙ `coherence` живёт МЕТОДОМ у коры (`cortical_resonator.coherence()`), а не полем —
            # это её живой продакшен-адрес (`autonomic`, `state_snapshot`, панель памяти)
            _co(rt),
            _f(vs, "_pace_abs"),
            float(world.speed) / max(1e-6, float(world.depth_law().get("v_design", 1.0))),
            _f(vs, "_pace_raw"),
        ))
    return np.asarray(rows, dtype=float)


FA, DC, PA, CO, PACE, TRUE, RAW = range(7)
NAMES = {FA: "_flow_agree", DC: "_depth_conf", PA: "_place_agree", CO: "coherence"}


def main():
    print("confidence_scale_probe — можно ли ИМИ взвешивать: три необходимых условия")
    print(f"\n{FRAMES} кадров · сиды {SEEDS} · {'город' if CITY else 'кольцо'}"
          f" · читаются только ТОЛСТЫЕ тики\n")
    runs = {s: run_one(s) for s in SEEDS}

    # ── ① ДВИЖЕТСЯ ЛИ ────────────────────────────────────────────────────────
    print("=== ① ДВИЖЕТСЯ ЛИ — вес, который не меняется, в сравнении сокращается ===")
    print(f"   {'имя':>14} {'есть':>7} {'медиана':>9} {'σ':>8} {'σ/уровень':>11} {'размах':>16}")
    moves = {}
    for k in (FA, DC, PA, CO):
        vals = np.concatenate([runs[s][:, k] for s in SEEDS])
        ok = np.isfinite(vals)
        v = vals[ok]
        if v.size == 0:
            print(f"   {NAMES[k]:>14} {'0%':>7}   —  величины НЕТ ни в одном кадре")
            moves[k] = False
            continue
        med, sd = float(np.median(v)), float(np.std(v))
        rel = sd / max(1e-9, abs(med))
        moves[k] = rel > 0.05
        print(f"   {NAMES[k]:>14} {100*ok.mean():>6.0f}% {med:>9.3f} {sd:>8.4f} {rel:>11.3f}"
              f" {f'{v.min():+.3f}…{v.max():+.3f}':>16}")
    print(f"   {'PASS' if all(moves.values()) else 'FAIL'} — "
          f"{'все четыре движутся' if all(moves.values()) else 'не движется: ' + ', '.join(NAMES[k] for k, v in moves.items() if not v)}")

    # ── ② СО-ПРИСУТСТВУЮТ ЛИ ─────────────────────────────────────────────────
    print("\n=== ② СО-ПРИСУТСТВУЮТ ЛИ — взвешивать можно только одновременное ===")
    have = {k: np.concatenate([np.isfinite(runs[s][:, k]) for s in SEEDS]) for k in (FA, DC, PA, CO)}
    keys = [FA, DC, PA, CO]
    print(f"   {'':>14} " + " ".join(f"{NAMES[k]:>14}" for k in keys))
    pairs_ok = 0
    for a in keys:
        cells = []
        for b in keys:
            both = float((have[a] & have[b]).mean())
            cells.append(f"{100*both:>13.0f}%")
            if a < b and both > 0.5:
                pairs_ok += 1
        print(f"   {NAMES[a]:>14} " + " ".join(cells))
    print(f"   {'PASS' if pairs_ok >= 1 else 'FAIL'} — пар, доступных вместе >50% кадров: {pairs_ok} из 6")

    # ── ③ ТРЕКАЕТ ЛИ СВОЮ ОШИБКУ ─────────────────────────────────────────────
    print("\n=== ③ ТРЕКАЕТ ЛИ СВОЮ ОШИБКУ — определение уверенности, а не её вид ===")
    print("   ⚠ истина есть ТОЛЬКО у темпа; у глубины и места её нет — эти строки НЕ печатаются")
    s3 = []
    for s in SEEDS:
        r = runs[s]
        ok = np.isfinite(r[:, FA]) & np.isfinite(r[:, PACE]) & np.isfinite(r[:, TRUE])
        if ok.sum() < 20:
            print(f"   сид {s}: точек мало ({int(ok.sum())}) — читать нельзя")
            continue
        err = np.abs(r[ok, PACE] - r[ok, TRUE])
        conf = r[ok, FA]
        if np.std(conf) < 1e-9 or np.std(err) < 1e-9:
            print(f"   сид {s}: одна из величин НЕ ДВИЖЕТСЯ (σ conf {np.std(conf):.4f} · "
                  f"σ err {np.std(err):.4f}) — корреляция вырождается")
            continue
        c = float(np.corrcoef(conf, -err)[0, 1])
        # ⊗ БАР БЫЛ «ХОТЬ НА ОДНОМ СИДЕ» И ЭТО НЕВЕРНО (поправлено 08-10 по собственному прогону:
        # +0.209 на сиде 0 против −0.048 на сиде 1 — разброс вокруг нуля, а гейт печатал PASS).
        # Один сид остаётся одним сидом; уверенность обязана трекать ошибку ВЕЗДЕ, иначе она не
        # уверенность, а совпадение.
        s3 = [] if s3 is False else s3
        s3.append(c)
        blind = float((r[ok, RAW] <= 0).mean())
        print(f"   сид {s}: corr(_flow_agree, −|ошибка темпа|) = {c:+.3f}  ({int(ok.sum())} точек)"
              f" · слепых кадров {100*blind:.0f}% · ошибка медиана {np.median(err):.3f}")
    ok3 = bool(s3) and min(s3) > 0.2
    print(f"   {'PASS' if ok3 else 'FAIL'} — "
          f"{'уверенность темпа знает, когда темп неверен НА ВСЕХ сидах' if ok3 else 'НЕ знает: '
             f'по сидам ' + ' / '.join(f'{c:+.3f}' for c in s3) + ' — разброс вокруг нуля, а не уверенность'}")

    print("\n=== verdict ===")
    ok_all = all(moves.values()) and pairs_ok >= 1 and ok3
    print(f"  {'PASS' if ok_all else 'FAIL'} — взвешивать ими можно")
    print("  ⊙ Что PASS/FAIL значит для работы: замысел «уверенности взвешивают друг друга» требует")
    print("    ВСЕХ ТРЁХ условий. Провал ① — величина есть константа и вес из неё не выйдет; провал")
    print("    ② — взвешивать нечего нечем; провал ③ — это не уверенность, и безразмерность её не")
    print("    спасает. ⊙ Шаблон, если PASS, уже стоит в дереве: `_earned_disparity` сшивает два")
    print("    источника ОТНОСИТЕЛЬНОЙ ТОЧНОСТЬЮ (когерентность² ⊥ (y−y₀)²), а не усреднением.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
