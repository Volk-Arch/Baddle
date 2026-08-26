"""field_reads — СКОЛЬКО У ПОЛЯ НАСТОЯЩИХ ВОПРОСОВ, А СКОЛЬКО ПЕРЕИМЕНОВАНИЙ.

⊙⊙⊙ ПОВОД (Игорь 08-30): «у нас поле 400 строк, кто нам запретит сразу сделать правильно? 12
вопросов или сколько там у поля вырождены, настоящих может быть меньше, чтения почти дублируют друг
друга. Вопрос в том — ЧТО МОЖНО ПОЛУЧИТЬ С ПОЛЯ.»

Дом уже считает избыточность ДВУХ видов и ни одного — этого: `redundancy_probe` ловит повторный
ВЫЗОВ за тик, `value_census` — величину без читателя. Оба смотрят на КОД. Здесь спрашивается
СОДЕРЖИМОЕ: два чтения, посчитанные разными телами и оба живые, могут нести ОДНУ величину.

## ⚠ ПОЧЕМУ МЕРА — РАНГОВАЯ, А НЕ КОРРЕЛЯЦИЯ И НЕ AUC

Вырождение, которое ищем, есть ПЕРЕКОДИРОВКА: `z = 1/q`, `absorb = −ln(1−fig)`. Обычная корреляция
их не поймает (связь нелинейна), а ранговая ловит ТОЧНО, потому что монотонная функция рангов не
меняет. Это же свойство сегодня убило мою гипотезу с другой стороны: AUC слеп к поправке, одинаковой
для всех клеток. ⇒ мера выбирается вопросом; вопрос здесь — «одно и то же ли это, с точностью до
единицы измерения».

    непрерывное ⊕ непрерывное   |ρ| Спирмена на ОБЩИХ конечных клетках
    маска ⊕ маска               Жаккар — доля совпадения при объединении
    маска ⊕ непрерывное         AUC непрерывного против маски (0.5 = ничего общего)

## ПРЕ-РЕГИСТРАЦИЯ — написана ДО прогона

  ⓪ САМОПРОВЕРКА. Чтение против самого себя = 1.000; СЛУЧАЙНАЯ карта против всех ≈ 0. Не так —
    прибор сломан, и остальным его числам верить нельзя.
  ① НАЗВАНЫ ЗАРАНЕЕ как заведомо вырожденные (видно из кода, замер обязан подтвердить):
    `z`↔`near` · `absorb`↔`figure` · `img`↔`view_f` · `_noise`↔σ · `_noise_ch`↔σ_m.
    Не подтвердится — ошибка в приборе, а не открытие.
  ② ВОПРОС: сколько СРЕДИ ОСТАЛЬНЫХ пар с |ρ| ≥ 0.95, то есть неотличимых по содержанию.
  ③ ОХВАТ: чтение, отвечающее меньше чем в 1% клеток, есть вопрос, который поле не задаёт.

## ⚠ ЧЕГО ЭТОТ ПРИБОР НЕ ВИДИТ

  · многоканальное сводится НОРМОЙ по последней оси — два разных цвета с одной яркостью он
    сочтёт одинаковыми;
  · он мерит ОДИН кадр накопленного поля, а не поведение во времени: `flow` судится тем же, чем
    статические, и это ему невыгодно;
  · высокий |ρ| говорит «одна величина», но НЕ говорит, какая из двух первична.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_wide .venv/Scripts/python.exe scripts/field_reads_probe.py
     FR_N — кадров прогреть (8)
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

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_wide"))
N = int(os.environ.get("FR_N", 8))
SAME = float(os.environ.get("FR_SAME", 0.95))     # что считать «одним и тем же»


def _flat(a):
    """Карта → один вещественный столбец. Многоканальное сводится НОРМОЙ (см. оговорку выше)."""
    a = np.asarray(a)
    if a.dtype == bool:
        return a.reshape(-1).astype(float), True
    a = a.astype(float)
    if a.ndim == 3:
        a = np.linalg.norm(np.nan_to_num(a), axis=-1)
    return a.reshape(-1), False


def _rank(x):
    r = np.empty(len(x), float)
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x), dtype=float)
    return r


def _spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 256:
        return float("nan")
    x, y = _rank(a[m]), _rank(b[m])
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return float("nan")
    return float(abs(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy)))


def _jaccard(a, b):
    A, B = a > 0.5, b > 0.5
    u = (A | B).sum()
    return float((A & B).sum() / u) if u else float("nan")


def _auc(x, pos):
    m = np.isfinite(x)
    x, pos = x[m], pos[m] > 0.5
    a, b = x[pos], x[~pos]
    if len(a) < 64 or len(b) < 64:
        return float("nan")
    r = _rank(x) + 1.0
    return float(abs(2.0 * ((r[pos].sum() - len(a) * (len(a) + 1) / 2.0)
                            / (len(a) * len(b))) - 1.0))


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    from adapters.phase_visual import set_retina
    from process.carla_host import EYE_H_M, v_design_h
    from process.vision_core import Psi

    law = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M), "eye_h": float(EYE_H_M),
           "horizon_frac": 0.5, "heading_frac": 0.5}
    need = ("frames.npy", "frames_right.npy")
    if not all(os.path.exists(os.path.join(DATA, f)) for f in need):
        print(f"  [SKIP] нужны {', '.join(need)} в {DATA}")
        return 0
    frames, rights = (np.load(os.path.join(DATA, f), mmap_mode="r") for f in need)
    _wp, _lp = os.path.join(DATA, "frames_wide.npy"), os.path.join(DATA, "wide.npy")
    wides = np.load(_wp, mmap_mode="r") if os.path.exists(_wp) else None
    wide_law = None
    if wides is not None and os.path.exists(_lp):
        wide_law = dict(law, fov_deg=float(np.load(_lp).tolist()[0]))

    import inspect

    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    ok = set(inspect.signature(rt.feed_video_frame).parameters)
    sc = None
    for i in range(min(N, len(frames))):
        set_retina(np.asarray(frames[i]).shape[1])
        kw = dict(depth_law=law, skip_recall=True, dt=0.06,
                  frame_right=np.asarray(rights[i]))
        if wide_law is not None:
            kw["frame_wide"], kw["wide_law"] = np.asarray(wides[i]), wide_law
        rt.feed_video_frame(np.asarray(frames[i]), **{k: v for k, v in kw.items() if k in ok})
        vs = next((getattr(rt, n) for n in dir(rt)
                   if hasattr(getattr(rt, n, None), "_scene")), None)
        sc = getattr(vs, "_scene", None)
    if sc is None or getattr(sc, "q", None) is None:
        print("  [SKIP] поле не построилось")
        return 0

    # ⊗⊗⊗⊗ СОСТОЯНИЕ ВХОДИТ В ПЕРЕПИСЬ НАРАВНЕ С ЧТЕНИЯМИ. Первая редакция сравнивала чтения только
    # МЕЖДУ СОБОЙ — и объявила `_noise` · `figure` · `img` одинокими, тогда как каждое из них есть
    # ПСЕВДОНИМ поля состояния (`sigma` · `fig` · `view`). Близнец, лежащий вне переписи, для неё
    # не существует, и прибор печатает «одиноких 13» с невидимой половиной. `near` попался лишь
    # потому, что рядом случайно оказался `z`.
    STATE = ("q", "sigma", "sigma_m", "view", "fig", "fig_sigma", "edge_e", "res_view",
             "src_q", "src_view")
    names = [f"·{k}" for k in STATE] + list(Psi._READ.keys())
    cols, kind, cover = {}, {}, {}
    n_cell = int(np.size(sc.q))
    for nm in names:
        try:
            v = getattr(sc, nm[1:] if nm.startswith("·") else nm)
        except Exception as e:
            print(f"  ⊗ `{nm}` не отвечает: {type(e).__name__}")
            continue
        if v is None or np.ndim(v) == 0 or np.size(v) < n_cell:
            cover[nm] = float("nan")
            kind[nm] = "СКАЛЯР/НЕТ"
            continue
        col, is_mask = _flat(v)
        if col.size != n_cell:
            cover[nm] = float("nan")
            kind[nm] = f"ФОРМА {np.shape(v)}"
            continue
        cols[nm] = col
        # ⚠ У МЕТОК МОЛЧАНИЕ ЕСТЬ НОЛЬ, А НЕ `nan`, и «доля конечных» считала бы их ответом:
        #   первая редакция печатала `regions` 100.0%, то есть «область есть всюду».
        _lab = nm.endswith("regions")
        kind[nm] = "метки" if _lab else ("маска" if is_mask else "карта")
        cover[nm] = float((col > 0.5).mean() if (is_mask or _lab)
                          else np.isfinite(col).mean())

    rng = np.random.default_rng(0)
    cols["⊙случайное"] = rng.random(n_cell)
    kind["⊙случайное"] = "карта"
    cover["⊙случайное"] = 1.0

    print(f"\nfield_reads · {os.path.basename(DATA)} · Ψ {np.shape(sc.q)} = {n_cell} клеток"
          f" · кадров {N}\n")
    print(f"{'чтение':<16}{'что отдаёт':<12}{'ОТВЕЧАЕТ':>10}")
    for nm in names:
        if nm not in cover:
            continue
        c = cover[nm]
        _f = "—" if not np.isfinite(c) else f"{c:.1%}"
        # ⚠ ВЫРОЖДЕНИЕ ДВУСТОРОННЕЕ: маска, истинная ВЕЗДЕ, различает ровно столько же, сколько
        #   маска, истинная НИГДЕ. Первая редакция ловила только редкую и печатала `seen` 100.0%
        #   как здоровое чтение.
        _deg = np.isfinite(c) and kind[nm] in ("маска", "метки") and (c < 0.01 or c > 0.99)
        _w = "  ⊗ НЕ РАЗЛИЧАЕТ (константа)" if _deg else ""
        print(f"{nm:<16}{kind[nm]:<12}{_f:>10}{_w}")

    ks = [k for k in cols]
    print(f"\n⊙ БЛИЗОСТЬ — пары, неотличимые по содержанию (|ρ| ≥ {SAME:.2f})")
    pairs = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            ma, mb = kind[a] == "маска", kind[b] == "маска"
            if ma and mb:
                v, how = _jaccard(cols[a], cols[b]), "Жаккар"
            elif ma != mb:
                x, p = (cols[b], cols[a]) if ma else (cols[a], cols[b])
                v, how = _auc(x, p), "AUC±"
            else:
                v, how = _spearman(cols[a], cols[b]), "ρ"
            if np.isfinite(v):
                pairs.append((v, a, b, how))
    pairs.sort(reverse=True)
    for v, a, b, how in pairs:
        if v < SAME:
            break
        print(f"   {a:<16} ≡ {b:<16} {how:>7} {v:.4f}")

    print("\n⓪ САМОПРОВЕРКА")
    _self = _spearman(cols[ks[0]], cols[ks[0]])
    _rnd = max((v for v, a, b, _ in pairs if "⊙случайное" in (a, b)), default=float("nan"))
    print(f"   само с собой {_self:.4f} (обязано 1.0) · СЛУЧАЙНОЕ против лучшего "
          f"{_rnd:.4f} (обязано мало)")
    _bad = (abs(_self - 1.0) > 1e-6) or (np.isfinite(_rnd) and _rnd > 0.5)
    print(f"   [{'FAIL — числам выше верить нельзя' if _bad else 'ОК'}]")

    # ⊙⊙⊙⊙ «ПОЧТИ ДУБЛИРУЮТ» — вопрос Игоря, и бар на него не отвечает. Пара ниже 0.95 не есть
    #   «разные вещи»: она есть «настолько же разные». Поэтому у КАЖДОГО чтения печатается его
    #   ближайший и число — читатель видит расстояние, а не вердикт.
    print("\n⊙ БЛИЖАЙШИЙ У КАЖДОГО — насколько чтения вообще различны")
    best = {}
    for v, a, b, how in pairs:
        for x, y in ((a, b), (b, a)):
            if x not in best:
                best[x] = (v, y, how)
    for nm in names:
        if nm not in cols:
            continue
        v, y, how = best.get(nm, (float("nan"), "—", ""))
        _t = "≡ ОДНО И ТО ЖЕ" if v >= SAME else ("почти" if v >= 0.80 else "")
        print(f"   {nm:<16}{y:<16}{how:>7} {v:.4f}   {_t}")

    print("\n⊙ ЧТО ОСТАЁТСЯ — чтения, у которых НЕТ близнеца")
    twinned = {a for v, a, b, _ in pairs if v >= SAME for a in (a, b)}
    alone = [k for k in ks if k not in twinned and k != "⊙случайное"]
    print("   " + " · ".join(alone) if alone else "   (нет)")
    print(f"\n   ИТОГО: чтений {len(ks) - 1} · с близнецом {len(twinned - {'⊙случайное'})}"
          f" · одиноких {len(alone)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
