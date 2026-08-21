"""circular_gate — НЕСЁТ ЛИ ПРИТЯЗАНИЕ ХОТЬ БИТ СВЕРХ ТОЙ ВЕЛИЧИНЫ, О КОТОРОЙ ОНО. Гейт, а не отчёт.

⊗⊗⊗⊗ ПОЧЕМУ ПОНАДОБИЛСЯ. За 08-21/22 дом поймал ТРИ величины на одной болезни, и каждую вручную,
случайно и порознь:

    `conf` канала в новой единице   есть `1/(1 + σ_d/|d|)` — МОНОТОННАЯ ФУНКЦИЯ `|d|`, то есть чистая
                                    функция самой карты; «честность» её выросла 0.544 → 0.815 и не
                                    значила НИЧЕГО
    эфферентная копия вергенции     бралась у ПРОШЛОГО ИЗМЕРЕНИЯ фовеи: удерживаемый угол совпал с
                                    уровнем приора до ЧЕТВЁРТОГО ЗНАКА (1.5758 против 1.5758)
    хвост гейта честности           есть `|Δd|/d` — ДЕЛЕНИЕ НА СУДИМУЮ ВЕЛИЧИНУ ⇒ внутри корзины
                                    5-10 м AUC(`|d|`) = 0.996, и «единственная честная величина»
                                    08-20 (0.8217) оказалась измерителем ДАЛЬНОСТИ

⊙⊙ Все три — один класс: **величина тайно есть функция того, что она судит**. `wiring` ловит мёртвые
провода, `swallowed` — проглоченные дефекты, а этот класс не ловил НИЧТО: он даёт правдоподобные
числа и виден, только если спросить иначе.

## ⊗⊗⊗⊗ И ВОПРОСОВ ЗДЕСЬ ДВА, А НЕ ОДИН — ПЕРВАЯ РЕДАКЦИЯ ИХ СЛЕПИЛА И ОТКАЗАЛАСЬ ЧИТАТЬСЯ САМА

Я объявил, что круговое притязание «выглядит умелым, а в слоях садится на 0.5». Самопроверка
провалилась и была права: **на ЧЕСТНОМ хвосте круговое притязание не выглядит умелым вовсе** — оно
сразу даёт ~0.5. Высоким оно выглядит ТОЛЬКО когда хвост сам заражён судимой величиной. То есть:

    ЗАРАЖЁН ЛИ ХВОСТ      спрашивается у ДВОЙНИКА: что даёт `|величина|` сама против этого хвоста.
                          Высоко — вопрос поставлен неверно, и любые притязания под ним нечитаемы
    НЕСЁТ ЛИ ПРИТЯЗАНИЕ   спрашивается В СЛОЯХ: величина, лишь повторяющая карту, внутри слоя
                          постоянна и получает ровно 0.5

⇒ гейт печатает оба и проверяет себя обоими: подделка обязана сесть на 0.5, эталон (из истины) —
подняться, а СТАРОЕ определение хвоста (`|Δ|/значение`) обязано зажечь двойника. Не сработало —
строки читать нельзя.

## ЧТО ПЕЧАТАЕТСЯ

    AUC сырой            отделяет ли притязание ХВОСТ ошибки вообще
    AUC | слои ВЕЛИЧИНЫ  то же ВНУТРИ узких слоёв по самой величине — ГЛАВНОЕ ЧИСЛО гейта
    AUC | слои ИСТИНЫ    то же внутри слоёв по истине — честность в собственном смысле
    ДВОЙНИК              что даёт `|величина|` сама — заражённость хвоста

## ВЕРДИКТЫ (пре-регистрированы)

    ⊗⊗ ПЕРЕВЁРНУТО   AUC в слоях < 0.45 — уверено ровно там, где врёт; потребитель взвесит задом наперёд
    ⊗ НЕ НЕСЁТ       |AUC в слоях − 0.5| < 0.05 — своего бита нет, всё умение занято у карты
    ✓ несёт своё     AUC в слоях ≥ 0.55

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/circular_gate.py
     CG_N — кадров (10) · CG_STRATA — слоёв (20) · CG_TAIL — доля слоя, считаемая хвостом (0.20)
"""
import inspect
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("CG_N", 10))
STRATA = int(os.environ.get("CG_STRATA", 20))
TAIL = float(os.environ.get("CG_TAIL", 0.20))


def _auc(x, pos):
    """AUC «больше значит pos». nan, если одной из групп мало."""
    x, pos = np.asarray(x, float), np.asarray(pos, bool)
    g = np.isfinite(x)
    x, pos = x[g], pos[g]
    a, b = x[pos], x[~pos]
    if len(a) < 32 or len(b) < 32:
        return float("nan")
    r = np.empty(len(x), float)
    r[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1)
    return float((r[pos].sum() - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def _auc_strat(x, pos, by):
    """AUC ВНУТРИ узких слоёв по `by`, сведённая весом слоя.

    ⊙ Это и снимает подделку: величина, лишь ПОВТОРЯЮЩАЯ `by`, внутри его слоя постоянна и получает
    ровно 0.5 — как и должна."""
    x, pos, by = np.asarray(x, float), np.asarray(pos, bool), np.asarray(by, float)
    g = np.isfinite(x) & np.isfinite(by)
    x, pos, by = x[g], pos[g], by[g]
    if x.size < 256:
        return float("nan")
    e = np.quantile(by, np.linspace(0.0, 1.0, STRATA + 1))
    e[-1] += 1e-9
    num = den = 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        m = (by >= lo) & (by < hi)
        if m.sum() < 128 or pos[m].sum() < 16 or (~pos[m]).sum() < 16:
            continue
        a = _auc(x[m], pos[m])
        if np.isfinite(a):
            num += a * m.sum(); den += m.sum()
    return float(num / den) if den > 0 else float("nan")


def _tail(err, by):
    """ХВОСТ = верхняя пятина ошибки ВНУТРИ слоя по `by` — так он не наследует форму `by`."""
    err, by = np.asarray(err, float), np.asarray(by, float)
    out = np.zeros(err.shape, bool)
    g = np.isfinite(err) & np.isfinite(by)
    if g.sum() < 256:
        return out
    e = np.quantile(by[g], np.linspace(0.0, 1.0, STRATA + 1))
    e[-1] += 1e-9
    for lo, hi in zip(e[:-1], e[1:]):
        m = g & (by >= lo) & (by < hi)
        if m.sum() >= 128:
            out[m] = err[m] >= np.quantile(err[m], 1.0 - TAIL)
    return out


def _verdict(strat):
    if not np.isfinite(strat):
        return "⊘ мало данных"
    if strat < 0.45:
        return "⊗⊗ ПЕРЕВЁРНУТО"
    if abs(strat - 0.5) < 0.05:
        return "⊗ НЕ НЕСЁТ"
    return "✓ несёт своё"


def main() -> int:
    from adapters.phase_visual import set_retina
    from process.carla_host import EYE_H_M, v_design_h
    from process.video import _sample_angles

    law = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M), "eye_h": float(EYE_H_M),
           "horizon_frac": 0.5, "heading_frac": 0.5}
    need = ("frames.npy", "frames_right.npy", "depths.npy")
    if not all(os.path.exists(os.path.join(DATA, f)) for f in need):
        print(f"  [SKIP] нужны {', '.join(need)} в {DATA}")
        return 0
    frames, rights, deps = (np.load(os.path.join(DATA, f), mmap_mode="r") for f in need)

    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    ok = set(inspect.signature(rt.feed_video_frame).parameters)
    acc, used = {}, 0
    for i in range(min(N, len(frames))):
        fr = np.asarray(frames[i])
        set_retina(fr.shape[1])
        kw = dict(depth_law=law, skip_recall=True, dt=0.06, thin=False,
                  frame_right=np.asarray(rights[i]))
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in ok})
        vs = next((getattr(rt, n) for n in dir(rt)
                   if hasattr(getattr(rt, n, None), "_scene")
                   and hasattr(getattr(rt, n, None), "_last_masks")), None)
        sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None or i < 4:
            continue
        used += 1
        zt = _sample_angles(np.asarray(deps[i], float) / float(EYE_H_M), law, sc.th_y, sc.th_x)
        z = np.asarray(sc.z, float)
        m = np.isfinite(zt) & (zt > 2.0) & (zt < 40.0) & np.isfinite(z)
        e_z = np.abs(z - zt)
        nz = getattr(sc, "_noise", None)
        nz = None if nz is None else np.asarray(nz, float)
        # ⊙ ДВА ЗАВЕДОМЫХ СЛУЧАЯ — без них ноль остальных строк ничего не значит.
        fake = -1.0 / (1.0 + 0.25 / np.maximum(np.abs(z), 1e-6))   # чистая функция самой величины
        honest = e_z                                               # взято у ИСТИНЫ
        # ⊗ СТРОКА `conf` СНЯТА ВМЕСТЕ С ВЕЛИЧИНОЙ (08-23): гейт объявил её «не несёт» (0.543 в
        #   слоях), и сцена больше не публикует уверенность — наружу идёт ОШИБКА, а разрешимость
        #   берёт потребитель у ТОЙ величины, которой живёт.
        rows = [("z", "noise (σ сцены)", z, nz, e_z, zt),
                ("z", "⊙ подделка из |z|", z, fake, e_z, zt),
                ("z", "⊙ эталон из ИСТИНЫ", z, honest, e_z, zt)]
        # ⊙ У «торчит» СВОЯ ошибка — промах ВЕРДИКТА против геометрического пола, а не дальности.
        if sc.figure is not None and getattr(sc, "fig_sigma", None) is not None:
            fg = np.asarray(sc.figure, float)
            gnd = zt > 0.9 / np.maximum(np.tan(np.asarray(sc.th_y, float))[:, None], 1e-9)
            e_f = np.abs(np.clip(fg, 0.0, 1.0) - np.where(gnd, 0.0, 1.0))
            rows.append(("figure", "своя σ вердикта", fg,
                         np.asarray(sc.fig_sigma, float), e_f, zt))
        for name, claim_name, val, claim, err, tru in rows:
            if claim is None:
                continue
            mm = m & np.isfinite(claim) & np.isfinite(val) & np.isfinite(err)
            acc.setdefault((name, claim_name), []).append(
                (val[mm], claim[mm], err[mm], tru[mm]))

    if not used:
        print("  [SKIP] сцена не построилась ни на одном кадре")
        return 0
    print(f"\ncircular_gate · {os.path.basename(DATA)} · кадров {used} · слоёв {STRATA} · "
          f"хвост = верхняя {TAIL:.0%} ошибки ВНУТРИ слоя по истине")
    print("  ⊙ вопрос: несёт ли притязание хоть бит СВЕРХ той величины, о которой оно\n")
    print(f"  {'величина':<9}{'притязание':<24}{'AUC сырой':>11}{'| слои ВЕЛИЧИНЫ':>17}"
          f"{'| слои ИСТИНЫ':>15}{'ДВОЙНИК':>10}   вердикт")
    bad, chk, twin_honest = [], {}, {}
    for (name, claim_name), rr in acc.items():
        val = np.concatenate([r[0] for r in rr]); claim = np.concatenate([r[1] for r in rr])
        err = np.concatenate([r[2] for r in rr]); tru = np.concatenate([r[3] for r in rr])
        t = _tail(err, tru)
        if t.sum() < 64:
            continue
        raw, s_val = _auc(claim, t), _auc_strat(claim, t, val)
        s_tru, twin = _auc_strat(claim, t, tru), _auc(np.abs(val), t)
        v = _verdict(s_val)
        print(f"  {name:<9}{claim_name:<24}{raw:>11.3f}{s_val:>17.3f}"
              f"{s_tru:>15.3f}{twin:>10.3f}   {v}")
        twin_honest[name] = twin
        if "подделка" in claim_name:
            chk["fake"] = v.startswith("⊗ НЕ НЕСЁТ")
            # ⊙ ТРЕТЬЯ САМОПРОВЕРКА: старое определение хвоста (`|Δ|/значение`) обязано ЗАЖЕЧЬ
            #   двойника — иначе колонка «заражённость» ничего не сторожит.
            t_rel = (err / np.maximum(np.abs(tru), 1e-9)) > 0.20
            chk["dirty"] = _auc(np.abs(val), t_rel)
        elif "эталон" in claim_name:
            chk["true"] = v.startswith("✓")
        elif v.startswith("⊗"):
            bad.append(f"{name}/{claim_name}")

    print("\n" + "=" * 92)
    print("САМОПРОВЕРКА (без неё ноль ничего не значит)")
    d = chk.get("dirty", float("nan"))
    print(f"   подделка села на 0.5: {'ДА' if chk.get('fake') else '⊗ НЕТ'}   ·   "
          f"эталон поднялся: {'ДА' if chk.get('true') else '⊗ НЕТ'}")
    print(f"   старый хвост (`|Δ|/значение`) зажигает двойника: {d:.3f} против "
          f"{twin_honest.get('z', float('nan')):.3f} на честном — "
          f"{'ДА' if np.isfinite(d) and d >= 0.65 else '⊗ НЕТ'}")
    if not (chk.get("fake") and chk.get("true") and np.isfinite(d) and d >= 0.65):
        print("   ⊗ ПРИБОР НЕ ОТВЕЧАЕТ НА СВОЙ ВОПРОС — строки выше читать нельзя")
        return 1
    print("\nГЕЙТ")
    if bad:
        print(f"   [FAIL] притязаний без своего бита: {len(bad)} — {' · '.join(bad)}")
        print("   ⊙ «не несёт» значит: всё умение занято у карты · «перевёрнуто» значит: "
              "потребитель, взвесивший этим, взвесит задом наперёд")
        return 1
    print("   [PASS] каждое притязание несёт что-то сверх своей величины")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
